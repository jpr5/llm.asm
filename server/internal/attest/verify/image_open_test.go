//go:build tpmsim

package verify

import (
	"context"
	"encoding/hex"
	"io"
	"net/http"
	"strconv"
	"strings"
	"testing"
	"time"
)

// openEvidence: with attest_open=1 or TIE_ATTEST_OPEN=1 the evidence needs no token, and
// nothing else changes; without one it is held back (http.asm, http.s: attest_take), and
// what is held back never reaches the TPM. signed counts what the hardware has signed.
func (h *qemuGuest) openEvidence(ctx context.Context, t *testing.T, exp Expect, signed func() int) {
	t.Helper()
	h.says("http: GET /v1/attestation needs no token")
	ask := func(method, path string, auth ...string) (int, []byte, string) {
		t.Helper()
		req := must(http.NewRequestWithContext(ctx, method, h.url+path, nil))
		req.Header["Authorization"] = auth
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		return resp.StatusCode, b, resp.Header.Get("Retry-After")
	}
	evidence := "/v1/attestation?nonce=" + hex.EncodeToString(exp.Nonce)
	refused := func(why, retry string) {
		t.Helper()
		n := signed()
		if code, b, again := ask("GET", evidence); code != 429 || !strings.Contains(string(b), `"rate_limited"`) || !strings.Contains(string(b), why) || retry != "" && again != retry {
			t.Errorf("%d, again in %q: %.300s", code, again, b)
		}
		if signed() != n {
			t.Error("what was refused has cost a signature")
		}
	}
	for _, c := range []struct {
		method, path string
		auth         []string
		code         int
	}{
		{"GET", evidence, []string{"Bearer wrong"}, 401},
		{"GET", evidence, []string{"Bearer "}, 401},
		{"GET", evidence, []string{""}, 401},
		{"POST", evidence, nil, 401},
		{"HEAD", evidence, nil, 401},
		{"GET", "/v1/attestation/", nil, 401},
		{"GET", "/v1/models", nil, 401},
		{"GET", "/v1/internal/boot", nil, 401},
		{"POST", "/v1/internal/poweroff", nil, 401},
		{"POST", "/v1/chat/completions", nil, 401},
	} {
		if code, b, _ := ask(c.method, c.path, c.auth...); code != c.code {
			t.Errorf("%s %s %q: %d, not %d: %.300s", c.method, c.path, c.auth, code, c.code, b)
		}
	}
	n := signed()
	for range 6 { // these are refused for what they ask, and take no place
		for path, want := range map[string]int{"/v1/attestation": 400, "/v1/attestation?nonce=abcd": 400,
			evidence + "&receipt=00": 401, evidence + "&receipt=" + strings.Repeat("77", 32): 401, evidence + "&receipt=": 401,
			"/v1/attestation?receipt=" + strings.Repeat("77", 32) + "&" + evidence[len("/v1/attestation?"):]: 401} {
			if code, b, _ := ask("GET", path); code != want {
				t.Fatalf("%s: %d: %.300s", path, code, b)
			}
		}
	}

	// an answer that its reader doesn't take: the server has a request in work
	req := must(http.NewRequestWithContext(ctx, "POST", h.url+"/v1/chat/completions",
		strings.NewReader(`{"stream":true,"max_tokens":20000,"messages":[{"role":"user","content":"`+strings.Repeat("a", 250000)+`"}]}`)))
	req.Header.Set("Authorization", "Bearer "+h.token)
	chat, err := http.DefaultClient.Do(req)
	if err != nil || chat.StatusCode != 200 {
		t.Fatalf("%v, %v", chat, err)
	}
	for range 6 {
		refused("nothing else to do", "1")
	}
	if signed() != n {
		t.Error("signed for a stranger while a request ran")
	}
	if code, b, _ := ask("GET", evidence, "Bearer "+h.token); code != 200 {
		t.Errorf("with the token, meanwhile: %d: %.300s", code, b)
	}
	chat.Body.Close()
	for end := time.Now().Add(20 * time.Second); ; time.Sleep(200 * time.Millisecond) {
		code, b, again := ask("GET", evidence) // the first place
		if code == 200 {
			wantNone(t, verifyBody(t, b, exp))
			break
		}
		if code != 429 || again != "1" || time.Now().After(end) {
			t.Fatalf("after the request: %d, %q: %.300s", code, again, b)
		}
	}

	start, got := time.Now(), 1
	wait := 0
	for wait == 0 {
		code, b, again := ask("GET", evidence)
		switch {
		case code == 200:
			got++
		case code == 429:
			wait, _ = strconv.Atoi(again)
		}
		if code != 200 && code != 429 || got > 50 {
			t.Fatalf("%d: %.300s", code, b)
		}
	}
	// (a place more comes back every 10 s)
	if most := 5 + int((time.Since(start)+11*time.Second)/(10*time.Second)); got < 5 || got > most || wait < 1 || wait > 10 {
		t.Errorf("%d at once in %v, and then wait %d s", got, time.Since(start), wait)
	}
	refused("too many requests", "")
	for range 3 {
		if code, b, _ := ask("GET", evidence, "Bearer "+h.token); code != 200 {
			t.Errorf("whoever has the token is not held back: %d: %.300s", code, b)
		}
	}
	time.Sleep(time.Duration(wait) * time.Second)
	if code, b, _ := ask("GET", evidence); code != 200 {
		t.Errorf("one more after %d s: %d: %.300s", wait, code, b)
	}
	refused("too many requests", "")
	h.chat(t)
}
