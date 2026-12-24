package main

// tie verify --attest URL --receipt FILE: what the server is asked for. What is
// checked of its answer is in internal/attest/verify.

import (
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func TestReceiptIsAskedFor(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("no python3")
	}
	var mu sync.Mutex
	var asked []url.Values
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		asked = append(asked, r.URL.Query())
		mu.Unlock()
		http.Error(w, `{"error":{"code":"unknown_receipt"}}`, http.StatusNotFound)
	}))
	defer ts.Close()
	file := func(s string) string {
		p := filepath.Join(t.TempDir(), "receipt.json")
		os.WriteFile(p, []byte(s), 0o644)
		return p
	}
	const receipt = `{"spec":"replay-receipt/0","created":1}`
	h := sha256.Sum256([]byte(receipt))
	for _, c := range []struct{ what, file, want, out string }{
		{"the no-OS image's", file(receipt), hex.EncodeToString(h[:]), "unknown_receipt"},
		{"a whole answer, with blanks", file(`{"choices":[], "receipt": ` + strings.ReplaceAll(receipt, ",", " ,\n ") + `}`), hex.EncodeToString(h[:]), "unknown_receipt"},
		{"a signed one", testdata + "aws-snp-receipt-answer.json", "", "unknown_receipt"},
		{"none", file(`{"choices":[]}`), "", "no receipt in it"},
	} {
		mu.Lock()
		asked = nil
		mu.Unlock()
		code, out := runWith(t, python, "../../../scripts/tie", "verify", "--attest", ts.URL, "--receipt", c.file)
		if code != 2 || !strings.Contains(out, c.out) {
			t.Errorf("%s: exit %d\n%s", c.what, code, out)
		}
		mu.Lock()
		asked := asked
		mu.Unlock()
		if none := c.what == "none"; none && len(asked) == 0 {
			continue
		}
		if len(asked) != 1 || len(asked[0].Get("nonce")) != 64 || asked[0].Get("receipt") != c.want {
			t.Errorf("%s: asked for %v", c.what, asked)
		}
	}
	if code, out := runWith(t, python, "../../../scripts/tie", "verify", "--attest", ts.URL, "--request", file("x")); code != 2 || !strings.Contains(out, "--request needs --receipt FILE") {
		t.Errorf("a request alone: exit %d\n%s", code, out)
	}
}
