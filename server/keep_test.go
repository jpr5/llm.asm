package main

import (
	"bytes"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/binary"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

const longKey = "0123456789abcdef0123456789abcdef"

// Whose prompt a request brings: two requests have the same owner only with the same token,
// certificate and key; with PROMPT_CACHE=key there is none without a key. On a server that asks for
// neither token nor certificate the address counts.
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
		o, e := (&Server{cfg: Config{PromptCache: mode, APIKey: token}}).ownerOf(r, key)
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
	if *of("key", "tok", cert("one"), str("k")) != *of("token", "tok", cert("one"), str("k")) {
		t.Error("the same request has another owner the second time")
	}
	from := func(addr string, key *string) [32]byte {
		r := httptest.NewRequest("POST", "/v1/chat/completions", nil)
		r.RemoteAddr = addr
		o, e := (&Server{cfg: Config{PromptCache: "token"}}).ownerOf(r, key)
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

// The owner is a GENERATE's last 32 bytes; only an engine that keeps prompts gets it, and says how much it had.
func TestOwnerFrame(t *testing.T) {
	r := GenRequest{Segments: []Segment{{Kind: segText, Text: []byte("hi")}}, MaxTokens: 5, TopP: 1, Reset: true,
		Bias: []TokenBias{{ID: 1, Bias: 2}}, Grammar: &Grammar{Kind: grammarJSONObject}}
	without, err := r.Encode()
	if err != nil {
		t.Fatal(err)
	}
	r.Owner = &[32]byte{1, 2, 31: 3}
	with, err := r.Encode()
	if err != nil {
		t.Fatal(err)
	}
	want := append(bytes.Clone(without), r.Owner[:]...)
	binary.LittleEndian.PutUint32(want, uint32(len(want)-8))
	binary.LittleEndian.PutUint32(want[8:], binary.LittleEndian.Uint32(want[8:])|flagOwner)
	if !bytes.Equal(with, want) {
		t.Errorf("% x\nwant\n% x", with, want)
	}
	if b, _ := r.forEngine(ReadyInfo{Features: readyScoreInSlot}).Encode(); !bytes.Equal(b, without) || r.Owner == nil {
		t.Error("an engine that keeps no prompts is told of the owner")
	}
	if b, _ := r.forEngine(ReadyInfo{Features: readyKeepsPrompt}).Encode(); !bytes.Equal(b, with) {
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
	}{{"", "token"}, {"-prompt-cache off", "off"}, {"-prompt-cache key", "key"}, {"-prompt-cache token -api-key x", "token"}, {"-no-api-key", "token"},
		{"-prompt-cache yes", ""}, {"-prompt-cache=", ""}} {
		got, _, err := parseConfig(strings.Fields(c.args), io.Discard)
		if (err == nil) != (c.want != "") || err == nil && got.PromptCache != c.want {
			t.Errorf("%s: %q, %v", c.args, got.PromptCache, err)
		}
	}
	t.Setenv("PROMPT_CACHE", "off")
	if c, _, err := parseConfig(nil, io.Discard); err != nil || c.PromptCache != "off" {
		t.Errorf("PROMPT_CACHE=off: %q, %v", c.PromptCache, err)
	}
}
