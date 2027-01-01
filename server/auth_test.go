package main

import (
	"bytes"
	"crypto/tls"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

const testKey = "s3cret-token-for-the-test"

// do sends one request -> (response, body); auth is the Authorization
// header value, or empty for none.
func do(t *testing.T, c *http.Client, method, url, auth, body string) (*http.Response, string) {
	t.Helper()
	req, err := http.NewRequest(method, url, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	if auth != "" {
		req.Header.Set("Authorization", auth)
	}
	resp, err := c.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp, string(b)
}

func wantUnauthorized(t *testing.T, what string, resp *http.Response, body string) {
	t.Helper()
	if resp.StatusCode != 401 || resp.Header.Get("WWW-Authenticate") != "Bearer" ||
		!strings.Contains(body, `"code":"invalid_api_key"`) || !strings.Contains(body, `"type":"invalid_request_error"`) {
		t.Errorf("%s: %d, WWW-Authenticate %q, body %q", what, resp.StatusCode, resp.Header.Get("WWW-Authenticate"), body)
	}
}

func TestAPIKey(t *testing.T) {
	eng := newFake("Hel", "lo")
	var logs lockedBuffer
	cfg := testConfig()
	cfg.APIKey = testKey
	s := NewServer(cfg, eng, slog.New(slog.NewTextHandler(&logs, nil)))
	hts := httptest.NewServer(tested(s))
	t.Cleanup(hts.Close)
	ts := hts.URL
	c := http.DefaultClient

	// the health endpoints need no token
	if resp, body := do(t, c, "GET", ts+"/healthz", "", ""); resp.StatusCode != 200 || body != "ok\n" {
		t.Errorf("healthz without a token: %d %q", resp.StatusCode, body)
	}
	if resp, body := do(t, c, "GET", ts+"/readyz", "", ""); resp.StatusCode != 200 || body != "ready\n" {
		t.Errorf("readyz without a token: %d %q", resp.StatusCode, body)
	}
	// everything else does, also unknown paths and other methods on the health paths
	for _, rq := range [][2]string{{"GET", "/v1/models"}, {"POST", "/v1/chat/completions"}, {"GET", "/metrics"},
		{"GET", "/nothing"}, {"POST", "/healthz"}, {"POST", "/readyz"}, {"GET", "/healthz/x"}} {
		resp, body := do(t, c, rq[0], ts+rq[1], "", chatBody)
		wantUnauthorized(t, rq[0]+" "+rq[1]+" without a token", resp, body)
	}
	for _, auth := range []string{"Bearer wrong", "Bearer " + testKey + "x", "Bearer " + testKey[:len(testKey)-1], "Bearer",
		"Bearer ", "Basic " + testKey, testKey, "Bearer " + strings.ToUpper(testKey), "Bearer x " + testKey} {
		resp, body := do(t, c, "GET", ts+"/v1/models", auth, "")
		wantUnauthorized(t, "Authorization "+auth, resp, body)
	}
	// the right token
	for _, auth := range []string{"Bearer " + testKey, "bearer " + testKey} {
		if resp, body := do(t, c, "GET", ts+"/v1/models", auth, ""); resp.StatusCode != 200 || !strings.Contains(body, `"qwen3-0.6b"`) {
			t.Errorf("models with %q: %d %q", auth, resp.StatusCode, body)
		}
	}
	if resp, body := do(t, c, "GET", ts+"/metrics", "Bearer "+testKey, ""); resp.StatusCode != 200 || !strings.Contains(body, "asmllm_engine_up 1") {
		t.Errorf("metrics with the token: %d", resp.StatusCode)
	}
	if resp, body := do(t, c, "GET", ts+"/nothing", "Bearer "+testKey, ""); resp.StatusCode != 404 {
		t.Errorf("unknown path with the token: %d %q", resp.StatusCode, body)
	}
	if resp, body := do(t, c, "POST", ts+"/v1/chat/completions", "Bearer "+testKey, chatBody); resp.StatusCode != 200 || !strings.Contains(body, `"content":"Hello"`) {
		t.Errorf("chat with the token: %d %q", resp.StatusCode, body)
	}
	resp, body := do(t, c, "POST", ts+"/v1/chat/completions", "Bearer "+testKey, streamBody)
	if resp.StatusCode != 200 || !strings.HasSuffix(body, "data: [DONE]\n\n") {
		t.Errorf("stream with the token: %d %q", resp.StatusCode, body)
	}
	eng.mu.Lock()
	calls := eng.calls
	eng.mu.Unlock()
	if calls != 2 {
		t.Errorf("engine called %d times, want 2", calls)
	}
	// the request log has a line per request and never the token
	if l := logs.String(); strings.Contains(l, testKey) || !strings.Contains(l, "status=401") {
		t.Errorf("request log:\n%s", l)
	}

	// without a token configured nothing is asked for
	_, open := newTestServer(t, newFake("x"), nil)
	if resp, _ := do(t, c, "GET", open.URL+"/v1/models", "", ""); resp.StatusCode != 200 {
		t.Errorf("models without a configured token: %d", resp.StatusCode)
	}
}

// With TLS, and with client certificates required too: both must be right.
func TestAPIKeyTLS(t *testing.T) {
	clientCA := newTestCA(t, "client CA")
	cp, kp := clientCA.issue(t, "client")
	clientCert, err := tls.X509KeyPair(cp, kp)
	if err != nil {
		t.Fatal(err)
	}
	for _, mtls := range []bool{false, true} {
		f := startTLS(t, newFake("Hel", "lo"), func(c *Config) {
			c.APIKey = testKey
			if mtls {
				c.TLSClientCA = filepath.Join(filepath.Dir(c.TLSCert), "clients.pem")
				writeFile(t, c.TLSClientCA, clientCA.pem)
			}
		}, nil)
		for _, h2 := range []bool{false, true} {
			name := protoName(h2)
			anon, withCert := f.client(h2, nil), f.client(h2, &clientCert)
			for _, c := range []*http.Client{anon, withCert} {
				if resp, _ := do(t, c, "GET", f.url+"/readyz", "", ""); resp.StatusCode != 200 {
					t.Errorf("%s mtls=%v readyz: %d", name, mtls, resp.StatusCode)
				}
			}
			// certificate (if required) without the token
			resp, body := do(t, withCert, "GET", f.url+"/v1/models", "", "")
			wantUnauthorized(t, name+" certificate without a token", resp, body)
			// token without the certificate
			resp, body = do(t, anon, "GET", f.url+"/v1/models", "Bearer "+testKey, "")
			if mtls && (resp.StatusCode != 401 || !strings.Contains(body, "client_certificate_required")) {
				t.Errorf("%s token without a certificate: %d %q", name, resp.StatusCode, body)
			}
			if !mtls && resp.StatusCode != 200 {
				t.Errorf("%s token over TLS: %d %q", name, resp.StatusCode, body)
			}
			// both
			resp, body = do(t, withCert, "POST", f.url+"/v1/chat/completions", "Bearer "+testKey, streamBody)
			if resp.StatusCode != 200 || (resp.ProtoMajor == 2) != h2 || !strings.HasSuffix(body, "data: [DONE]\n\n") {
				t.Errorf("%s mtls=%v stream with token and certificate: %s %d %q", name, mtls, resp.Proto, resp.StatusCode, body)
			}
			closeIdle(anon)
			closeIdle(withCert)
		}
		if code := probe(f.cfg); code != 0 {
			t.Errorf("mtls=%v: probe with a token configured: %d", mtls, code)
		}
		if strings.Contains(f.logs.String(), testKey) {
			t.Errorf("token in the log:\n%s", f.logs.String())
		}
	}
}

func TestAPIKeyConfig(t *testing.T) {
	for _, name := range []string{"TIE_API_KEY", "TIE_API_KEY_FILE", "TIE_TLS_CERT", "TIE_TLS_KEY", "TIE_TLS_CLIENT_CA", "TIE_LISTEN"} {
		t.Setenv(name, "")
		os.Unsetenv(name) // restored by t.Setenv's cleanup
	}
	dir := t.TempDir()
	file, empty := filepath.Join(dir, "key"), filepath.Join(dir, "empty")
	writeFile(t, file, []byte("\n  "+testKey+" \r\nsecond line\n"))
	writeFile(t, empty, []byte(" \n\n"))

	c, _, err := parseConfig(nil, io.Discard)
	if err != nil || c.APIKey != "" {
		t.Fatalf("default: %v %q", err, c.APIKey)
	}
	if c, _, err = parseConfig([]string{"-api-key", testKey}, io.Discard); err != nil || c.APIKey != testKey {
		t.Fatalf("flag: %v %q", err, c.APIKey)
	}
	if c, _, err = parseConfig([]string{"-api-key-file", file}, io.Discard); err != nil || c.APIKey != testKey {
		t.Fatalf("file: %v %q", err, c.APIKey)
	}
	for _, bad := range [][]string{
		{"-api-key", testKey, "-api-key-file", file},
		{"-api-key-file", empty},
		{"-api-key-file", filepath.Join(dir, "missing")},
		{"-api-key", "two words"},
	} {
		if _, _, err := parseConfig(bad, io.Discard); err == nil {
			t.Errorf("accepted %v", bad)
		}
	}
	t.Setenv("TIE_API_KEY", "from-env")
	if c, _, err = parseConfig(nil, io.Discard); err != nil || c.APIKey != "from-env" {
		t.Fatalf("env: %v %q", err, c.APIKey)
	}
	if c, _, err = parseConfig([]string{"-api-key", testKey}, io.Discard); err != nil || c.APIKey != testKey {
		t.Fatalf("flag over env: %v %q", err, c.APIKey)
	}
	if _, _, err = parseConfig([]string{"-api-key-file", file}, io.Discard); err == nil {
		t.Error("TIE_API_KEY with -api-key-file accepted")
	}
	// the usage text and the errors never show the token
	var out bytes.Buffer
	parseConfig([]string{"-h"}, &out)
	_, _, err = parseConfig([]string{"-api-key", testKey, "-api-key-file", file, "-nonsense"}, &out)
	if !strings.Contains(out.String(), "-api-key") || strings.Contains(out.String(), "from-env") ||
		strings.Contains(out.String(), testKey) || err == nil || strings.Contains(err.Error(), testKey) {
		t.Errorf("usage or error shows the token: %v\n%s", err, out.String())
	}
	os.Unsetenv("TIE_API_KEY")
	t.Setenv("TIE_API_KEY_FILE", file)
	if c, _, err = parseConfig(nil, io.Discard); err != nil || c.APIKey != testKey {
		t.Fatalf("TIE_API_KEY_FILE: %v %q", err, c.APIKey)
	}

	// the clear-text warning: token set, no TLS, listen address not loopback
	for _, tc := range []struct {
		listen, key, cert string
		want              bool
	}{
		{":8080", testKey, "", true},
		{"0.0.0.0:8080", testKey, "", true},
		{"[::]:8080", testKey, "", true},
		{"10.0.0.5:8080", testKey, "", true},
		{"example.internal:8080", testKey, "", true},
		{"127.0.0.1:8080", testKey, "", false},
		{"[::1]:8080", testKey, "", false},
		{"localhost:8080", testKey, "", false},
		{":8080", testKey, "tls.crt", false},
		{":8080", "", "", false},
	} {
		if got := apiKeyInClear(Config{Listen: tc.listen, APIKey: tc.key, TLSCert: tc.cert}); got != tc.want {
			t.Errorf("apiKeyInClear(%+v) = %v", tc, got)
		}
	}
}

// With TIE_ATTEST_OPEN=1 the evidence needs no token, and nothing else changes.
func TestAttestOpen(t *testing.T) {
	cfg := testConfig()
	cfg.APIKey = testKey
	next := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, "through") })
	ask := func(h http.Handler, method, path, auth string) int {
		w, r := httptest.NewRecorder(), httptest.NewRequest(method, path, nil)
		if auth != "" {
			r.Header.Set("Authorization", auth)
		}
		h.ServeHTTP(w, r)
		return w.Code
	}
	const evidence = "/v1/attestation?nonce=000102030405060708090a0b0c0d0e0f"
	guard, _ := newTestServer(t, newFake(""), nil)
	if c := ask(guard.requireAPIKey(testKey, nil, next), "GET", evidence, ""); c != 401 {
		t.Errorf("off by default: %d", c)
	}
	h := guard.requireAPIKey(testKey, &evidenceLimit{}, next)
	// what is refused for its nonce or its receipt uses up nothing
	for range evidenceBurst {
		for _, q := range []string{"", "?nonce=", "?nonce=00", "?nonce=zz", "?nonce=" + strings.Repeat("00", 65), evidence[len("/v1/attestation"):] + "&receipt=00"} {
			if c := ask(h, "GET", "/v1/attestation"+q, ""); c != 200 {
				t.Fatalf("%q was counted: %d", q, c)
			}
		}
	}
	for _, c := range []struct {
		method, path, auth string
		code               int
	}{
		{"GET", evidence, "", 200},
		{"GET", evidence, "Bearer wrong", 401},
		{"POST", evidence, "", 401},
		{"HEAD", evidence, "", 401},
		{"GET", "/v1/attestation/", "", 401},
		{"GET", "//v1/attestation", "", 401},
		{"GET", "/v1/attestation/../models", "", 401},
		{"GET", "/v1/build", "", 401},
		{"GET", "/v1/models", "", 401},
		{"GET", "/metrics", "", 401},
		{"POST", "/v1/chat/completions", "", 401},
	} {
		if got := ask(h, c.method, c.path, c.auth); got != c.code {
			t.Errorf("%s %s %q: %d, want %d", c.method, c.path, c.auth, got, c.code)
		}
	}
	for range evidenceBurst - 1 {
		if c := ask(h, "GET", evidence, ""); c != 200 {
			t.Errorf("within the limit: %d", c)
		}
	}
	if c := ask(h, "GET", evidence, ""); c != 429 {
		t.Errorf("past the limit: %d", c)
	}
	if c := ask(h, "GET", evidence, "Bearer "+testKey); c != 200 {
		t.Errorf("whoever has the token is not held back: %d", c)
	}

	l, now := &evidenceLimit{}, time.Now()
	for i := range evidenceBurst {
		if w := l.take(now); w != 0 {
			t.Errorf("%d: wait %s", i, w)
		}
	}
	if w := l.take(now.Add(evidenceEvery / 4)); w != evidenceEvery*3/4 {
		t.Errorf("wait %s", w)
	}
	if l.take(now.Add(evidenceEvery)) != 0 || l.take(now.Add(evidenceEvery)) == 0 {
		t.Error("one more each time")
	}
	late := now.Add(1000 * evidenceEvery)
	for range evidenceBurst {
		l.take(late)
	}
	if l.take(late) == 0 {
		t.Error("what was not used adds up")
	}

	dir := t.TempDir()
	for _, args := range [][]string{{"-attest-open"}, {"-attest-machine-secret-file", dir + "/x"}} { // without -attest they would do nothing
		if _, _, err := parseConfig(args, io.Discard); err == nil || !strings.Contains(err.Error(), "need -attest") {
			t.Errorf("%q: %v", args, err)
		}
	}
}

// TIE_KEEP_MB is a number of MiB, or the start stops; the engine inherits it.
func TestKeepMB(t *testing.T) {
	t.Setenv("TIE_KEEP_MB", "")
	for _, v := range []string{"-1", "1.5", "4g", "all", "0x10", "99999999999999999999"} {
		os.Setenv("TIE_KEEP_MB", v)
		if _, _, err := parseConfig(nil, io.Discard); err == nil || !strings.HasPrefix(err.Error(), "TIE_KEEP_MB=") {
			t.Errorf("TIE_KEEP_MB=%s: %v", v, err)
		}
	}
	for v, want := range map[string]string{"": "", "0": "0", " 4096 ": "4096", "010": "10"} {
		os.Setenv("TIE_KEEP_MB", v)
		if _, _, err := parseConfig(nil, io.Discard); err != nil || os.Getenv("TIE_KEEP_MB") != want {
			t.Errorf("TIE_KEEP_MB=%q: %v, and the engine gets %q", v, err, os.Getenv("TIE_KEEP_MB"))
		}
	}
}

// A switch set to neither yes nor no stops the start, too.
func TestSwitchesAreClear(t *testing.T) {
	for _, name := range []string{"TIE_EXACT", "TIE_ATTEST", "TIE_ATTEST_OPEN", "TIE_NO_API_KEY", "TIE_DRAFT_ADAPT", "TIE_RECEIPTS", "TIE_DRAFT"} {
		t.Setenv(name, "")
	}
	for _, name := range []string{"TIE_EXACT", "TIE_ATTEST", "TIE_ATTEST_OPEN", "TIE_NO_API_KEY", "TIE_DRAFT_ADAPT", "TIE_RECEIPTS", "TIE_DRAFT"} {
		for _, v := range []string{"y", "enabled", "2", "1;"} {
			os.Setenv(name, v)
			if _, _, err := parseConfig(nil, io.Discard); err == nil || !strings.HasPrefix(err.Error(), name+"=") {
				t.Errorf("%s=%s: %v", name, v, err)
			}
		}
		for _, v := range []string{"", " ", "0", "No", "off"} {
			os.Setenv(name, v)
			if _, _, err := parseConfig(nil, io.Discard); err != nil {
				t.Errorf("%s=%s: %v", name, v, err)
			}
		}
	}
	os.Setenv("TIE_EXACT", "Yes")
	if c, _, err := parseConfig(nil, io.Discard); err != nil || !c.Exact {
		t.Error("TIE_EXACT=Yes: ", err)
	}
	for _, v := range []string{"1", "true", " Yes ", "ON"} { // the engine inherits it, and reads 1 alone
		os.Setenv("TIE_DRAFT", v)
		if _, _, err := parseConfig(nil, io.Discard); err != nil || os.Getenv("TIE_DRAFT") != "1" {
			t.Errorf("TIE_DRAFT=%s: %v, and the engine gets %q", v, err, os.Getenv("TIE_DRAFT"))
		}
	}
	for _, v := range []string{"", "0", "False", "no", "off"} {
		os.Setenv("TIE_DRAFT", v)
		if _, _, err := parseConfig(nil, io.Discard); err != nil || os.Getenv("TIE_DRAFT") == "1" {
			t.Errorf("TIE_DRAFT=%s: %v, and the engine gets %q", v, err, os.Getenv("TIE_DRAFT"))
		}
	}
}

// A server that knows its clients by their address alone says so once at its start.
func TestSameAddress(t *testing.T) {
	lb := []netip.Prefix{netip.MustParsePrefix("10.0.0.0/8")}
	for _, tc := range []struct {
		c    Config
		want string // in the line; empty: no line
	}{
		{Config{NoAPIKey: true, PromptCache: keepByClient}, "share kept prompts and turns"},
		{Config{NoAPIKey: true, PromptCache: keepByToken}, "share kept prompts and turns"},
		{Config{NoAPIKey: true, PromptCache: keepByKey}, "share turns"},
		{Config{NoAPIKey: true, PromptCache: keepOff}, "share turns"},
		{Config{NoAPIKey: true, PromptCache: keepByToken, TrustedProxies: lb}, ""},
		{Config{APIKey: "k", PromptCache: keepByToken}, ""},
		{Config{TLSClientCA: "ca.pem", PromptCache: keepByToken}, ""},
	} {
		got := sameAddress(tc.c)
		if (got == "") != (tc.want == "") || !strings.Contains(got, tc.want) || got != "" && !strings.Contains(got, "TIE_TRUSTED_PROXIES") {
			t.Errorf("%+v: %q, want %q", tc.c, got, tc.want)
		}
	}
}

// A protection that is given but empty (a secret that did not arrive) stops the
// start and says how to go on; it never means "off".
func TestEmptyProtectionRefused(t *testing.T) {
	names := map[string]string{"TIE_API_KEY": "-api-key", "TIE_API_KEY_FILE": "-api-key-file", "TIE_TLS_CERT": "-tls-cert",
		"TIE_TLS_KEY": "-tls-key", "TIE_TLS_CLIENT_CA": "-tls-client-ca", "TIE_ATTEST_MACHINE_SECRET_FILE": "-attest-machine-secret-file"}
	for _, name := range []string{"TIE_API_KEY", "TIE_API_KEY_FILE", "TIE_TLS_CERT", "TIE_TLS_KEY", "TIE_TLS_CLIENT_CA", "TIE_ATTEST_MACHINE_SECRET_FILE", "TIE_NO_API_KEY", "TIE_LISTEN"} {
		t.Setenv(name, "")
		os.Unsetenv(name)
	}
	c, _, err := parseConfig(nil, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	// nothing set: no start, on loopback neither, and both ways on are there to copy
	for _, listen := range []string{c.Listen, "127.0.0.1:8080", "localhost:1"} {
		c.Listen = listen
		err := protected(c)
		if err == nil {
			t.Fatal("a server open to everyone starts on", listen)
		}
		for _, line := range []string{"export TIE_API_KEY=$(openssl rand -hex 32)", "export TIE_NO_API_KEY=1"} {
			if !strings.Contains(err.Error(), line) {
				t.Errorf("the message has no %q: %v", line, err)
			}
		}
	}
	for _, args := range [][]string{{"-api-key", testKey}, {"-no-api-key"}, {"-tls-cert", "a", "-tls-key", "b", "-tls-client-ca", "c"}} {
		if c, _, err := parseConfig(args, io.Discard); err != nil || protected(c) != nil {
			t.Error(args, err, protected(c))
		}
	}
	// TLS alone keeps the token off the wire, not the strangers out
	if c, _, err := parseConfig([]string{"-tls-cert", "a", "-tls-key", "b"}, io.Discard); err != nil || protected(c) == nil {
		t.Error("TLS without a token or a client CA starts: ", err)
	}
	for name, flag := range names {
		if _, _, err := parseConfig([]string{flag, ""}, io.Discard); err == nil || !strings.HasPrefix(err.Error(), flag+" is given but empty") {
			t.Errorf("%s \"\": %v", flag, err)
		}
		for _, v := range []string{"", " "} {
			if v != "" && name != "TIE_API_KEY" {
				continue // a path of blanks is a file that is not there
			}
			os.Setenv(name, v)
			_, _, err := parseConfig(nil, io.Discard)
			if err == nil || v == "" && !strings.HasPrefix(err.Error(), name+" is given but empty") {
				t.Errorf("%s=%q: %v", name, v, err)
			}
			if v == "" && strings.HasPrefix(name, "TIE_API_KEY") != strings.Contains(err.Error(), "TIE_NO_API_KEY=1") {
				t.Errorf("%s: how to go on: %v", name, err)
			}
		}
		os.Unsetenv(name)
	}
	// without a token on purpose, also where the variable is always there
	os.Setenv("TIE_API_KEY", "")
	os.Setenv("TIE_NO_API_KEY", "1")
	if c, _, err := parseConfig(nil, io.Discard); err != nil || c.APIKey != "" || protected(c) != nil {
		t.Error("TIE_NO_API_KEY=1: ", err)
	}
	if _, _, err := parseConfig([]string{"-api-key", testKey}, io.Discard); err == nil {
		t.Error("TIE_NO_API_KEY=1 with a token accepted")
	}
	os.Setenv("TIE_NO_API_KEY", "maybe") // not understood: not a yes
	if _, _, err := parseConfig(nil, io.Discard); err == nil {
		t.Error("TIE_NO_API_KEY=maybe opened the server")
	}
	os.Unsetenv("TIE_NO_API_KEY")
	if c, _, err := parseConfig([]string{"-api-key", testKey}, io.Discard); err != nil || c.APIKey != testKey {
		t.Error("a flag with a value over an empty variable: ", err)
	}
}
