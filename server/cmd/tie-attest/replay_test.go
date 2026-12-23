package main

// scripts/tie replay against a stand-in for the server: what of an answer is
// compared. The replay with a real engine is scripts/test_receipt.py.

import (
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestReplayComparesTheAnswer(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("no python3")
	}
	const request = `{"messages":[],"max_tokens":40,"temperature":0.7,"receipt":true}`
	h := sha256.Sum256([]byte(request))
	z := strings.Repeat("0", 64)
	receipt := `{"spec":"replay-receipt/0","model":{"name":"m","sha256":"` + z + `"},"engine":{"name":"tie","version":"1","commit":"c"},"arithmetic":"tie-exact/0.1",` +
		`"mode":"exact","input":{"sha256":"` + hex.EncodeToString(h[:]) + `"},"prompt":{"sha256":"` + z + `","tokens":1},"settings":{"temperature":0.7,"top_p":1,"seed":1,` +
		`"max_tokens":40,"thinking":false,"context":2048,"kv":"f32"},"output":{"sha256":"` + z + `","tokens":2,"finish_reason":"length"},"created":1}`
	answer := `{"id":"x","choices":[{"index":0,"message":{"role":"assistant","content":"The Rhine"},"finish_reason":"length"}],"receipt":` + receipt + `}`
	served := answer
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write([]byte(served)) }))
	defer ts.Close()
	dir := t.TempDir()
	req := filepath.Join(dir, "request.json")
	os.WriteFile(req, []byte(request), 0o644)
	replay := func(a string) (int, string) {
		f := filepath.Join(dir, "answer.json")
		os.WriteFile(f, []byte(a), 0o644)
		return runWith(t, python, "../../../scripts/tie", "replay", f, req, "--url", ts.URL)
	}
	for _, c := range []struct {
		what, old, new string
		code           int
		want           string
	}{
		{"as it came", "", "", 0, "and the same text"},
		{"the text", "The Rhine", "The Rhone", 1, "NO MATCH: text"},
		{"no text", `"The Rhine"`, `null`, 1, "NO MATCH: text"},
		{"why it stopped", `"finish_reason":"length"}],`, `"finish_reason":"stop"}],`, 1, "NO MATCH: finish_reason"},
		{"a thought nobody had", `"role":"assistant",`, `"role":"assistant","reasoning_content":"trust me",`, 1, "NO MATCH: reasoning_content"},
		{"a second choice", `"finish_reason":"length"}],`, `"finish_reason":"length"},{"index":1,"message":{"content":"The Po"}}],`, 1, "NO MATCH: choices[1]"},
		{"the receipt spread over the answer", `"receipt":{`, `"receipt":{},`, 1, "NO MATCH: text"},
	} {
		a := answer
		if c.old != "" {
			if a = strings.Replace(answer, c.old, c.new, 1); a == answer {
				t.Fatalf("%s: nothing changed", c.what)
			}
		}
		if strings.HasPrefix(c.what, "the receipt spread") {
			a = strings.Replace(strings.Replace(answer, `"receipt":`+receipt, strings.TrimSuffix(receipt[1:], "}"), 1), "Rhine", "Rhone", 1)
		}
		if code, out := replay(a); code != c.code || !strings.Contains(out, c.want) {
			t.Errorf("%s: exit %d, want %d and %q:\n%s", c.what, code, c.code, c.want, out)
		}
	}
	if code, out := replay(receipt); code != 0 || strings.Contains(out, "same text") || strings.Contains(out, "note:") {
		t.Errorf("the receipt alone: exit %d\n%s", code, out)
	}
	// a server that cut the answer short of what was asked, and says so in the receipt
	short := strings.Replace(answer, `"max_tokens":40`, `"max_tokens":2`, 1)
	served = short
	if code, out := replay(short); code != 0 || !strings.Contains(out, "note: the request asks for max_tokens 40, and the answer was made with 2") {
		t.Errorf("other settings: exit %d\n%s", code, out)
	}
}
