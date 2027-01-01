//go:build !nokept

package main

import (
	"bytes"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/binary"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
)

const longKey = "0123456789abcdef0123456789abcdef"

// Whose prompt a request brings: two requests have the same owner only with the same token,
// certificate and key; with TIE_PROMPT_CACHE=key there is none without a key. (The address and the user: TestOwnerIsOneClient.)
func TestOwnerOf(t *testing.T) {
	cert := func(raw string) *tls.ConnectionState {
		return &tls.ConnectionState{VerifiedChains: [][]*x509.Certificate{{{Raw: []byte(raw)}}}}
	}
	str := func(s string) *string { return &s }
	of := func(mode, token string, c *tls.ConnectionState, key *string, headers ...string) *[32]byte {
		t.Helper()
		r := httptest.NewRequest("POST", "/v1/chat/completions", nil)
		r.TLS = c
		for _, h := range headers {
			r.Header.Add("Cache-Control", h)
		}
		o, e := (&Server{eng: newFake(""), cfg: Config{PromptCache: mode, APIKey: token}}).ownerOf(r, key)
		if e != nil {
			t.Fatal(e)
		}
		return o
	}
	for _, c := range []struct {
		name string
		o    *[32]byte
		has  bool
	}{
		{"a key", of("key", "tok", nil, str("k")), true},
		{"no key", of("key", "tok", nil, nil), false},
		{"an empty key", of("key", "tok", nil, str("")), false},
		{"off", of("off", "tok", nil, str(longKey)), false},
		{"by token, no key", of("token", "tok", nil, nil), true},
		{"open, a short key", of("key", "", nil, str(longKey[1:])), false},
		{"open, a long key", of("key", "", nil, str(longKey)), true},
		{"a certificate, a short key", of("key", "", cert("one"), str("k")), true},
		{"a certificate, by token", of("token", "", cert("one"), nil), true},
		{"a certificate, no key", of("key", "", cert("one"), nil), false},
		{"by token, open: the address", of("token", "", nil, nil), true},
		{"unverified: no chain", of("key", "", &tls.ConnectionState{}, str("k")), false},
		{"no-cache", of("token", "tok", nil, str("k"), "max-age=0, No-Cache"), false},
		{"no-store", of("key", "tok", nil, str("k"), "x", "no-store"), false},
		{"another Cache-Control", of("key", "tok", nil, str("k"), "max-age=0"), true},
	} {
		if (c.o != nil) != c.has {
			t.Errorf("%s: an owner: %v, want %v", c.name, c.o != nil, c.has)
		}
	}
	seen := map[[32]byte]string{}
	for name, o := range map[string]*[32]byte{
		"k": of("key", "tok", nil, str("k")), "another key": of("key", "tok", nil, str("l")), "another token": of("key", "tok2", nil, str("k")),
		"moved over": of("key", "tokk", nil, str(longKey)), "the token's end in the key": of("key", "tok", nil, str("k"+longKey)),
		"a certificate": of("key", "tok", cert("one"), str("k")), "another one": of("key", "tok", cert("two"), str("k")), "no key": of("token", "tok", nil, nil),
		"a certificate, no key": of("token", "tok", cert("one"), nil), "another one, no key": of("token", "tok", cert("two"), nil),
		"no token, no key": of("token", "", nil, nil), "no token, a short key": of("token", "", nil, str("k")),
	} {
		if other, ok := seen[*o]; ok {
			t.Errorf("%s and %s have one owner", name, other)
		}
		seen[*o] = name
	}
	if *of("key", "tok", cert("one"), str("k")) != *of("key", "tok", cert("one"), str("k")) {
		t.Error("the same request has another owner the second time")
	}
	from := func(addr string, key *string) [32]byte {
		r := httptest.NewRequest("POST", "/v1/chat/completions", nil)
		r.RemoteAddr = addr
		o, e := (&Server{eng: newFake(""), cfg: Config{PromptCache: "token"}}).ownerOf(r, key)
		if e != nil || o == nil {
			t.Fatal(o, e)
		}
		return *o
	}
	if from("192.0.2.1:1", nil) != from("192.0.2.1:2", nil) || from("192.0.2.1:1", nil) == from("192.0.2.2:1", nil) ||
		from("192.0.2.1:1", str("k")) == from("192.0.2.2:1", str("k")) || from("192.0.2.1:1", str(longKey)) != from("192.0.2.2:1", str(longKey)) {
		t.Error("an open server: the owner doesn't go by the address, or by a key that nobody guesses")
	}
	if _, e := (&Server{}).ownerOf(httptest.NewRequest("POST", "/", nil), str(strings.Repeat("k", maxCacheKey+1))); e == nil || e.param != "prompt_cache_key" {
		t.Errorf("a key that is too long: %v", e)
	}
}

// Somebody at another address finds nothing of what a client has asked, whatever he knows and writes; the client himself does. The
// rows are requests of the client's and of somebody else's, or of his own again.
func TestOwnerIsOneClient(t *testing.T) {
	const him, other, lb = "203.0.113.7:5000", "198.51.100.9:5000", "10.0.0.2:5000"
	type req struct{ addr, header, cert, key, user, safety string }
	for _, c := range []struct {
		name, mode, token, proxies string
		a, b                       req
		same                       bool
	}{
		{"another connection of his", "client", "tok", "", req{addr: him}, req{addr: "203.0.113.7:6000"}, true},
		{"another address, one token", "client", "tok", "", req{addr: him}, req{addr: other}, false},
		{"another address, an open server", "client", "", "", req{addr: him}, req{addr: other}, false},
		{"another address, a short key", "client", "tok", "", req{addr: him, key: "k"}, req{addr: other, key: "k"}, false},
		{"another address, a short key, TIE_PROMPT_CACHE=key", "key", "tok", "", req{addr: him, key: "k"}, req{addr: other, key: "k"}, false},
		{"another address, his long key", "client", "tok", "", req{addr: him, key: longKey, user: `"u"`}, req{addr: other, key: longKey}, true},
		{"another address, his user", "client", "tok", "", req{addr: him, user: `"u"`}, req{addr: other, user: `"u"`}, false},
		{"another user", "client", "tok", "", req{addr: him, user: `"u"`}, req{addr: him, user: `"v"`}, false},
		{"a user and none", "client", "tok", "", req{addr: him, user: `"u"`}, req{addr: him}, false},
		{"no user, in two ways", "client", "tok", "", req{addr: him, user: "null"}, req{addr: him}, true},
		{"another safety_identifier", "client", "tok", "", req{addr: him, safety: `"u"`}, req{addr: him, safety: `"v"`}, false},
		{"a user is no safety_identifier", "client", "tok", "", req{addr: him, safety: `"u"`}, req{addr: him, user: `"u"`}, false},
		{"a user is no key", "client", "tok", "", req{addr: him, user: `"u"`}, req{addr: him, key: `"u"`}, false},
		{"TIE_PROMPT_CACHE=token: any address and user", "token", "tok", "", req{addr: him, user: `"u"`}, req{addr: other, user: `"v"`}, true},
		{"TIE_PROMPT_CACHE=token, an open server", "token", "", "", req{addr: him}, req{addr: other}, false},
		{"one certificate, two addresses", "client", "tok", "", req{addr: him, cert: "c"}, req{addr: other, cert: "c"}, true},
		{"two certificates, one address", "client", "tok", "", req{addr: him, cert: "c"}, req{addr: him, cert: "d"}, false},
		{"one certificate, two users", "client", "tok", "", req{addr: him, cert: "c", user: `"u"`}, req{addr: him, cert: "c", user: `"v"`}, false},
		{"two machines of an IPv6 /64", "client", "tok", "", req{addr: "[2001:db8:1:2::a]:5"}, req{addr: "[2001:db8:1:2::b]:5"}, false},
		{"IPv4, written as IPv6", "client", "tok", "", req{addr: him}, req{addr: "[::ffff:203.0.113.7]:5"}, true},
		{"a header that nobody asked for", "client", "tok", "", req{addr: him}, req{addr: other, header: "203.0.113.7"}, false},
		{"a load balancer that isn't named", "client", "tok", "", req{addr: lb, header: "203.0.113.7"}, req{addr: lb, header: "198.51.100.9"}, true},
		{"through the load balancer", "client", "tok", "10.0.0.2", req{addr: lb, header: "203.0.113.7"}, req{addr: lb, header: "198.51.100.9"}, false},
		{"through it, with his address in front", "client", "tok", "10.0.0.2", req{addr: lb, header: "203.0.113.7"}, req{addr: lb, header: "203.0.113.7, 198.51.100.9"}, false},
		{"himself, with something in front", "client", "tok", "10.0.0.2", req{addr: lb, header: "203.0.113.7"}, req{addr: lb, header: "192.0.2.1, 203.0.113.7"}, true},
		{"two load balancers, each named", "client", "tok", "10.0.0.2,10.0.0.3", req{addr: lb, header: "203.0.113.7"}, req{addr: "10.0.0.3:5", header: "203.0.113.7"}, true},
		{"past the load balancer, not named", "client", "tok", "10.0.0.2", req{addr: lb, header: "203.0.113.7"}, req{addr: "10.0.9.9:5", header: "203.0.113.7"}, false},
		{"past it, from the named range", "client", "tok", "10.0.0.0/16", req{addr: lb, header: "203.0.113.7"}, req{addr: "10.0.9.9:5", header: "203.0.113.7"}, false},
		{"through it, from the named range", "client", "tok", "10.0.0.0/16", req{addr: lb, header: "203.0.113.7"}, req{addr: lb, header: "203.0.113.7, 10.0.9.9"}, false},
		{"both from the named range", "client", "tok", "10.0.0.0/16", req{addr: lb, header: "10.0.8.8"}, req{addr: lb, header: "10.0.8.8, 10.0.9.9"}, false},
		{"an open server, from the named range", "token", "", "10.0.0.0/16", req{addr: lb, header: "203.0.113.7"}, req{addr: "10.0.9.9:5", header: "203.0.113.7"}, false},
		{"himself, a range named", "client", "tok", "10.0.0.0/16", req{addr: lb, header: "203.0.113.7"}, req{addr: "10.0.0.2:6", header: "203.0.113.7"}, true},
		{"behind a load balancer with a certificate of its own", "client", "tok", "10.0.0.2", req{addr: lb, header: "203.0.113.7", cert: "lb"}, req{addr: lb, header: "198.51.100.9", cert: "lb"}, false},
	} {
		proxies, err := parseProxies(c.proxies)
		if err != nil {
			t.Fatal(err)
		}
		s := &Server{eng: newFake(""), cfg: Config{PromptCache: c.mode, APIKey: c.token, TrustedProxies: proxies}}
		of := func(q req) [32]byte {
			r := httptest.NewRequest("POST", "/v1/chat/completions", nil)
			r.RemoteAddr = q.addr
			if q.header != "" {
				r.Header.Set("X-Forwarded-For", q.header)
			}
			if q.cert != "" {
				r.TLS = &tls.ConnectionState{VerifiedChains: [][]*x509.Certificate{{{Raw: []byte(q.cert)}}}}
			}
			o, e := s.ownerOf(r, &q.key, json.RawMessage(q.user), json.RawMessage(q.safety))
			if e != nil || o == nil {
				t.Fatalf("%s: %v, %v", c.name, o, e)
			}
			return *o
		}
		if same := of(c.a) == of(c.b); same != c.same {
			t.Errorf("%s: one owner: %v", c.name, same)
		}
	}
}

// What a client hears of it: the tokens kept with its key, and nothing without one.
func TestPromptCacheKey(t *testing.T) {
	f, kept := newFake("a"), uint32(7)
	f.kept = &kept
	_, ts := newTestServer(t, f, func(c *Config) { c.APIKey = "tok" })
	ask := func(more string, header string) (int, string) {
		req, _ := http.NewRequest("POST", ts.URL+"/v1/chat/completions", strings.NewReader(`{"messages":[{"role":"user","content":"hi"}]`+more+`}`))
		req.Header.Set("Authorization", "Bearer tok")
		if header != "" {
			req.Header.Set("Cache-Control", header)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		return resp.StatusCode, string(b)
	}
	const told = `"prompt_tokens_details":{"cached_tokens":7}`
	for _, more := range []string{`,"prompt_cache_key":"k"`, `,"prompt_cache_key":"k","stream":true,"stream_options":{"include_usage":true}`} {
		if code, b := ask(more, ""); code != 200 || !strings.Contains(b, told) || f.last.Owner == nil {
			t.Errorf("%s: %d %s", more, code, b)
		}
		if code, b := ask(more, "no-cache"); code != 200 || strings.Contains(b, "cached") || f.last.Owner != nil {
			t.Errorf("%s, no-cache: %d %s", more, code, b)
		}
	}
	for _, more := range []string{"", `,"prompt_cache_key":null`, `,"prompt_cache_key":""`} {
		if code, b := ask(more, ""); code != 200 || strings.Contains(b, "cached") || strings.Contains(b, "details") || f.last.Owner != nil {
			t.Errorf("%q: %d %s", more, code, b)
		}
	}
	if code, b := ask(`,"prompt_cache_key":"`+strings.Repeat("k", maxCacheKey+1)+`"`, ""); code != 400 || !strings.Contains(b, "prompt_cache_key") {
		t.Errorf("a key that is too long: %d %s", code, b)
	}
}

// Only a request with a prompt_cache_key may go on from fewer than 128 tokens, and only an engine that says so hears of it.
func TestKeyed(t *testing.T) {
	f, kept := newFake("a"), uint32(7)
	f.kept = &kept
	_, ts := newTestServer(t, f, func(c *Config) { c.APIKey, c.PromptCache = "tok", keepByToken })
	for more, keyed := range map[string]bool{"": false, `,"prompt_cache_key":""`: false, `,"prompt_cache_key":null`: false, `,"prompt_cache_key":"k"`: true} {
		req, _ := http.NewRequest("POST", ts.URL+"/v1/chat/completions", strings.NewReader(`{"messages":[{"role":"user","content":"hi"}]`+more+`}`))
		req.Header.Set("Authorization", "Bearer tok")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if f.last.Owner == nil || f.last.Keyed != keyed {
			t.Errorf("%q: owner %v, keyed %v", more, f.last.Owner != nil, f.last.Keyed)
		}
	}
	flags := func(r GenRequest, features uint32) uint32 {
		b, err := r.forEngine(ReadyInfo{Features: features}).Encode(leastRequest)
		if err != nil {
			t.Fatal(err)
		}
		return binary.LittleEndian.Uint32(b[8:]) & (flagOwner | flagKeyed)
	}
	r := GenRequest{Segments: []Segment{{Kind: segText, Text: []byte("hi")}}, MaxTokens: 5, TopP: 1, Owner: &[32]byte{1}, Keyed: true}
	for features, want := range map[uint32]uint32{0: 0, readyKeepsPrompt: flagOwner, readyKeepsPrompt | readyKeyed: flagOwner | flagKeyed} {
		if got := flags(r, features); got != want {
			t.Errorf("features %d: flags %d, not %d", features, got, want)
		}
	}
	r.Keyed = false
	if got := flags(r, readyKeepsPrompt|readyKeyed); got != flagOwner {
		t.Errorf("an owner that is no key: flags %d", got)
	}
}

// The owner is a GENERATE's last 32 bytes; only an engine that keeps prompts gets it, and says how much it had.
func TestOwnerFrame(t *testing.T) {
	r := GenRequest{Segments: []Segment{{Kind: segText, Text: []byte("hi")}}, MaxTokens: 5, TopP: 1, Reset: true,
		Bias: []TokenBias{{ID: 1, Bias: 2}}, Grammar: &Grammar{Kind: grammarJSONObject}}
	without, err := r.Encode(leastRequest)
	if err != nil {
		t.Fatal(err)
	}
	r.Owner = &[32]byte{1, 2, 31: 3}
	with, err := r.Encode(leastRequest)
	if err != nil {
		t.Fatal(err)
	}
	want := append(bytes.Clone(without), r.Owner[:]...)
	binary.LittleEndian.PutUint32(want, uint32(len(want)-8))
	binary.LittleEndian.PutUint32(want[8:], binary.LittleEndian.Uint32(want[8:])|flagOwner)
	if !bytes.Equal(with, want) {
		t.Errorf("% x\nwant\n% x", with, want)
	}
	if b, _ := r.forEngine(ReadyInfo{Features: readyScoreInSlot}).Encode(leastRequest); !bytes.Equal(b, without) || r.Owner == nil {
		t.Error("an engine that keeps no prompts is told of the owner")
	}
	if b, _ := r.forEngine(ReadyInfo{Features: readyKeepsPrompt}).Encode(leastRequest); !bytes.Equal(b, with) {
		t.Error("an engine that keeps prompts isn't told of the owner")
	}
	done := make([]byte, 40, 44)
	done[8] = 9
	if d, err := parseDone(done); err != nil || d.Kept || d.Cached != 0 {
		t.Errorf("%+v %v", d, err)
	}
	if d, err := parseDone(append(done, 8, 0, 0, 0)); err != nil || !d.Kept || d.Cached != 8 || d.NPrompt != 9 {
		t.Errorf("%+v %v", d, err)
	}
	if _, err := parseDone(append(done, 10, 0, 0, 0)); err == nil {
		t.Error("more tokens kept than the prompt has")
	}
}

// A chat's next message goes to the slot that has its start; others leave that slot alone while they can.
func TestPoolKeepsOwners(t *testing.T) {
	p, _, _ := newCountingPool(3, 0)
	a, b, c := &[32]byte{1}, &[32]byte{2}, &[32]byte{3}
	at := func(o *[32]byte) int {
		i, err := p.take(context.Background(), o, nil)
		if err != nil {
			t.Fatal(err)
		}
		return i
	}
	once := func(o *[32]byte) int { i := at(o); p.give(i); return i }
	for i, s := range []struct {
		o    *[32]byte
		want int
	}{{a, 0}, {b, 1}, {a, 0}, {nil, 2}, {nil, 2}, {b, 1}, {c, 2}, {&[32]byte{1}, 0}, {nil, 1}, {b, 1}, {nil, 2}} {
		if got := once(s.o); got != s.want {
			t.Fatalf("request %d: slot %d, want %d", i, got, s.want)
		}
	}
	if i := at(a); i != 0 {
		t.Fatalf("slot %d", i)
	}
	if i := at(a); i == 0 { // its slot is busy: another one, without waiting
		t.Fatal("two requests in one slot")
	}
}

// Everybody with the one token is one owner, so the prompts themselves say which slot a chat's next message goes to: the
// one that has the whole last one, and a new chat with the same instructions leaves that alone while there is another.
func TestPoolChatsOfOneOwner(t *testing.T) {
	p, _, _ := newCountingPool(3, 0)
	o := &[32]byte{1}
	once := func(o *[32]byte, segs ...Segment) int {
		i, err := p.take(context.Background(), o, segs)
		if err != nil {
			t.Fatal(err)
		}
		p.give(i)
		return i
	}
	text := func(parts ...string) Segment { return Segment{Kind: segText, Text: []byte(strings.Join(parts, ""))} }
	sys, end := strings.Repeat("the same instructions ", 100), "<|im_end|>\n<|im_start|>assistant\n"
	a1, b1 := sys+strings.Repeat("chat A ", 20), sys+strings.Repeat("chat B ", 20)
	a2, b2 := a1+"<|im_end|>\n<|im_start|>user\n"+strings.Repeat("more ", 50), b1+"<|im_end|>\n<|im_start|>user\n"+strings.Repeat("others ", 50)
	for i, s := range []struct {
		name string
		got  int
		want int
	}{
		{"A begins", once(o, text(a1, end)), 0},
		{"B begins the same way", once(o, text(b1, end)), 1},
		{"A goes on", once(o, text(a2, end)), 0},
		{"B goes on", once(o, text(b2, end)), 1},
		{"B once more", once(o, text(b2, end)), 1},
		{"A's words from somebody else", once(&[32]byte{2}, text(a2, end)), 2},
		{"another chat: the slot unused for the longest", once(o, text(strings.Repeat("something else ", 40))), 0},
		{"tokens in place of text", once(o, Segment{Kind: segTokens, Tokens: make([]uint32, 100)}), 1},
		{"and more of them", once(o, Segment{Kind: segTokens, Tokens: make([]uint32, 200)}), 1},
	} {
		if s.got != s.want {
			t.Errorf("%d, %s: slot %d, want %d", i, s.name, s.got, s.want)
		}
	}
}

// slotFake is one slot of an engine that has several.
type slotFake struct {
	*countingFake
	engine string
}

func (s slotFake) Owner() any { return s.engine }

// Only where prompts are kept does a request go to a busy engine for its own sake: OpenAI's clients send a prompt_cache_key by
// themselves, and an engine that keeps nothing would run two requests while another one runs none.
func TestPoolKeyWithoutCache(t *testing.T) {
	for _, keeps := range []bool{false, true} {
		_, fakes, _ := newCountingPool(4, 0)
		var ws []poolWorker
		hold, zero := make(chan struct{}), uint32(0)
		for i, f := range fakes {
			f.hold, f.started = hold, make(chan struct{})
			if keeps {
				f.kept = &zero
			}
			ws = append(ws, slotFake{f, []string{"one", "one", "two", "two"}[i]})
		}
		p := NewPool(ws)
		p.keeps[0], p.keeps[1], p.busy[0] = nil, &[32]byte{1}, true // the owner's slot, beside a busy one
		if !keeps {
			p.keeps[1] = nil
		}
		done := make(chan error)
		go func() {
			_, err := p.Generate(context.Background(), &GenRequest{MaxTokens: 1, Owner: &[32]byte{1}}, func(uint32, []byte) error { return nil })
			done <- err
		}()
		want := 2
		if keeps {
			want = 1
		}
		<-fakes[want].started
		close(hold)
		if err := <-done; err != nil {
			t.Fatal(err)
		}
		if owned := p.keeps[want] != nil; owned != keeps {
			t.Errorf("an engine that keeps prompts: %v; the slot is somebody's: %v", keeps, owned)
		}
	}
}

func TestPromptCacheSetting(t *testing.T) {
	for _, c := range []struct {
		args, want string
	}{{"", "client"}, {"-prompt-cache off", "off"}, {"-prompt-cache key", "key"}, {"-prompt-cache token -api-key x", "token"}, {"-prompt-cache client", "client"}, {"-no-api-key", "client"},
		{"-prompt-cache yes", ""}, {"-prompt-cache=", ""}} {
		got, _, err := parseConfig(strings.Fields(c.args), io.Discard)
		if (err == nil) != (c.want != "") || err == nil && got.PromptCache != c.want {
			t.Errorf("%s: %q, %v", c.args, got.PromptCache, err)
		}
	}
	t.Setenv("TIE_PROMPT_CACHE", "off")
	if c, _, err := parseConfig(nil, io.Discard); err != nil || c.PromptCache != "off" {
		t.Errorf("TIE_PROMPT_CACHE=off: %q, %v", c.PromptCache, err)
	}
}

// TIE_PROMPT_CACHE_MEMORY goes to a CPU engine as --keep-mem, and only where it says a number.
func TestPromptCacheMemory(t *testing.T) {
	for _, c := range []struct {
		env, args, want string
		ok              bool
	}{{"", "", "", true}, {"auto", "", "", true}, {"0", "", "--keep-mem 0", true}, {"512", "", "--keep-mem 512", true}, {"512", "-prompt-cache-memory 64", "--keep-mem 64", true},
		{"64", "-prompt-cache off", "", true}, {"64", "-engine /tie-gpu", "", true}, {"-2", "", "", false}, {"much", "", "", false}} {
		t.Setenv("TIE_PROMPT_CACHE_MEMORY", c.env)
		if c.env == "" {
			os.Unsetenv("TIE_PROMPT_CACHE_MEMORY")
		}
		got, _, err := parseConfig(strings.Fields(c.args), io.Discard)
		if (err == nil) != c.ok {
			t.Errorf("%q %s: %v", c.env, c.args, err)
			continue
		}
		if err != nil {
			continue
		}
		if a := strings.Join(engineArgv(got), " "); strings.Contains(a, "--keep-mem") != (c.want != "") || !strings.Contains(a, c.want) {
			t.Errorf("%q %s: %q", c.env, c.args, a)
		}
	}
}

// TIE_PROMPT_CACHE_SHARES: one share where all have the same token, five where clients have credentials of their own.
func TestPromptCacheShares(t *testing.T) {
	for _, c := range []struct {
		args, want string
	}{{"-api-key x", ""}, {"-no-api-key", "--keep-shares 5"}, {"-api-key x -tls-cert c -tls-key k -tls-client-ca a", "--keep-shares 5"},
		{"-api-key x -prompt-cache-shares 3", "--keep-shares 3"}, {"-no-api-key -prompt-cache-shares 1", ""}, {"-no-api-key -prompt-cache off", ""},
		{"-no-api-key -engine /tie-gpu", ""}, {"-prompt-cache-shares 16", "refused"}, {"-prompt-cache-shares -1", "refused"}} {
		got, _, err := parseConfig(strings.Fields(c.args), io.Discard)
		if (err != nil) != (c.want == "refused") {
			t.Errorf("%s: %v", c.args, err)
		}
		if err != nil {
			continue
		}
		if a := strings.Join(engineArgv(got), " "); strings.Contains(a, "--keep-shares") != (c.want != "") || !strings.Contains(a, c.want) {
			t.Errorf("%s: %q", c.args, a)
		}
	}
}

// Which requests have one share: the same token and certificate, or on an open server the same address, whatever their keys.
func TestShareOf(t *testing.T) {
	req := func(addr string, cert string) *http.Request {
		r := httptest.NewRequest("POST", "/v1/chat/completions", nil)
		r.RemoteAddr = addr
		if cert != "" {
			r.TLS = &tls.ConnectionState{VerifiedChains: [][]*x509.Certificate{{{Raw: []byte(cert)}}}}
		}
		return r
	}
	open, token := &Server{cfg: Config{}}, &Server{cfg: Config{APIKey: "t"}}
	a, b := req("192.0.2.1:5", ""), req("192.0.2.2:5", "")
	for _, c := range []struct {
		what string
		x, y *[32]byte
		same bool
	}{{"two addresses with one token", token.shareOf(a), token.shareOf(b), true}, {"two addresses, open", open.shareOf(a), open.shareOf(b), false},
		{"one address, two ports, open", open.shareOf(a), open.shareOf(req("192.0.2.1:6", "")), true},
		{"two certificates", token.shareOf(req("192.0.2.1:5", "c1")), token.shareOf(req("192.0.2.1:5", "c2")), false},
		{"one certificate, two addresses", open.shareOf(req("192.0.2.1:5", "c1")), open.shareOf(req("192.0.2.2:5", "c1")), true},
		{"a token and none", token.shareOf(a), open.shareOf(a), false}} {
		if (*c.x == *c.y) != c.same {
			t.Errorf("%s: the same share: %v", c.what, !c.same)
		}
	}
	// the owner is a part of the credential: no two shares have one owner
	key := longKey
	x, _ := open.ownerOf(a, &key)
	if y, _ := open.ownerOf(b, &key); *x != *y {
		t.Error("an open server's long key is no owner of its own")
	}
	g := GenRequest{Segments: []Segment{{Kind: segText, Text: []byte("hi")}}, MaxTokens: 5, TopP: 1, Owner: &[32]byte{1}, Share: &[32]byte{2}}
	for features, want := range map[uint32]uint32{0: 0, readyKeepsPrompt: flagOwner, readyKeepsPrompt | readyShares: flagOwner | flagShare} {
		b, err := g.forEngine(ReadyInfo{Features: features}).Encode(leastRequest)
		if err != nil {
			t.Fatal(err)
		}
		if got := binary.LittleEndian.Uint32(b[8:]) & (flagOwner | flagShare); got != want {
			t.Errorf("features %d: flags %d, not %d", features, got, want)
		}
		if want&flagShare != 0 && (b[len(b)-32] != 2 || b[len(b)-64] != 1) {
			t.Error("the share isn't behind the owner")
		}
	}
}
