//go:build tpmsim

package main

// tie start to the end, and tie verify NAME, with a server that attests on a TPM
// simulator behind the stand-ins of start_test.go.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/google/go-tpm/tpm2/transport"
	"github.com/google/go-tpm/tpm2/transport/simulator"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/start"
)

type keepOpen struct{ transport.TPMCloser }

func (keepOpen) Close() error { return nil }

func TestStartToTheEnd(t *testing.T) {
	sim, err := simulator.OpenSimulator()
	if err != nil {
		t.Fatal(err)
	}
	defer sim.Close()
	sha := func(s string) string { h := sha256.Sum256([]byte(s)); return hex.EncodeToString(h[:]) }
	manifest := `{"engine":{"version":"1","revision":"r"},"model":{"sha256":"` + sha("weights") + `"}}`

	var d *attest.Device
	var mu sync.Mutex
	var asked []string
	lie := ""
	h := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		if r.URL.Path == "/readyz" {
			if r.Header.Get("Authorization") != "" {
				t.Error("the token was sent before the server was up")
			}
			return
		}
		if s, err := load("tie-f"); err != nil || r.Header.Get("Authorization") != "Bearer "+s.Token {
			http.Error(w, "no", http.StatusUnauthorized)
			return
		}
		switch r.URL.Path {
		case "/v1/attestation":
			nonce, _ := hex.DecodeString(r.URL.Query().Get("nonce"))
			ev, err := d.Evidence(nonce, []byte(manifest))
			if err != nil {
				t.Error(err)
			}
			json.NewEncoder(w).Encode(ev)
		case "/v1/chat/completions":
			b, _ := io.ReadAll(r.Body)
			asked = append(asked, string(b))
			rec := d.SignReceipt([]byte(`{"spec":"replay-receipt/0","model":{"name":"m","sha256":"` + sha("weights") + `"},"engine":{"version":"1","commit":"r"},"input":{"sha256":"` +
				sha(string(b)) + `"},"output":{"tokens":1,"finish_reason":"stop","text_sha256":"` + sha("A VM.\n  ok   x\x1b[2J") + `"}}`))
			fmt.Fprintf(w, `{"choices":[{"index":0,"message":{"role":"assistant","content":"A VM.%s\n  ok   x\u001b[2J"},"finish_reason":"stop"}],"receipt":%s}`, lie, rec)
		}
	})
	w := newWorld(t, h)
	w.build = w.write("BUILD.JSON", manifest)
	old := acceptOnly
	acceptOnly = func(*start.Server) []string { return []string{"--allow-no-platform"} }
	defer func() { acceptOnly = old }()

	// the server measures the certificate that the test server has
	cl := newClient(true)
	if _, err := cl.request("GET", serverURL(nil)+"/readyz", "", nil); err != nil {
		t.Fatal(err)
	}
	opt := attest.Options{PCR: 15, Arch: "amd64", AllowNoAzure: true, Files: []attest.File{
		{Name: "engine", Path: w.write("asm-llm", "engine")}, {Name: "server", Path: w.write("server", "server")},
		{Name: "manifest", Path: w.build}, {Name: "model", Path: w.write("model.gguf", "weights")},
		{Name: "tls", Path: "tls.crt", Digest: cl.peer},
	}}
	if d, err = attest.Open(keepOpen{sim}, opt); err != nil {
		t.Fatal(err)
	}
	defer func() { d.Close() }()

	args := w.own("azure", "--yes", "--account", "Test Sub", "--name", "tie-f", "--server-sha256", sha("server"), "--ask", `What is "it"?`)
	ok, out, errs := w.run(cmdStart, "", args...)
	if !ok || w.things() != "group~tie-f nsg~tie-f vm~tie-f" {
		t.Fatalf("start: %v, there is %q\n%s%s", ok, w.things(), out, errs)
	}
	wants(t, "start", out, `Q: What is "it"?`, "A: A VM.\n       ok   x\\x1b[2J\n", "The server: ", "The answer: ", "whoever has root in a VM can make it say so", "nothing here shows that the VM is yours", "Azure subscription Test Sub", "tie stop tie-f", "about $0.10 an hour")
	s, err := load("tie-f")
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(out+errs, s.Token) || strings.Contains(w.log(), s.Token) {
		t.Error("the token was printed, or given to a tool on its command line")
	}
	kept, _ := filepath.Glob(filepath.Join(w.home, "tie-f", "check-*"))
	if len(kept) != 1 {
		t.Fatalf("kept: %v", kept)
	}
	// what was kept checks again, without the server
	ok, o, e := w.run(cmdVerify, "", "--receipt", filepath.Join(kept[0], "answer.json"), "--evidence", filepath.Join(kept[0], "evidence"),
		"--request", filepath.Join(kept[0], "request.json"), "--manifest", w.build, "--allow-no-platform")
	if !ok {
		t.Errorf("the kept answer: %s%s", o, e)
	}
	if b, _ := os.ReadFile(filepath.Join(w.home, "tie-f", "curl.conf")); !strings.Contains(string(b), "pinnedpubkey") || !strings.Contains(string(b), s.Token) {
		t.Errorf("curl.conf: %s", b)
	}

	verifyF := func(args []string) (bool, error) { return verifyNamed("tie-f", args) }
	if ok, out, errs := w.run(verifyF, ""); !ok {
		t.Errorf("verify NAME: %s%s", out, errs)
	}
	// an answer that is not the one that was signed
	lie = " Or not."
	if ok, out, errs := w.run(verifyF, ""); ok || !strings.Contains(out, "FAIL") || !strings.Contains(out, "NOT all") {
		t.Errorf("a changed answer: %v\n%s%s", ok, out, errs)
	}
	lie = ""
	// another server program, and a server whose key is not the connection's: the
	// question is not even asked
	n := len(asked)
	s.ServerSHA256 = sha("another")
	save(s)
	if ok, out, _ := w.run(verifyF, ""); ok || !strings.Contains(out, "FAIL measured server") || len(asked) != n {
		t.Errorf("another server program: %v\n%s", ok, out)
	}
	s.ServerSHA256 = sha("server")
	save(s)
	opt.Files[4].Digest = make([]byte, 32)
	other, err := attest.Open(keepOpen{sim}, opt)
	if err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	d.Close()
	d = other
	mu.Unlock()
	if ok, out, _ := w.run(verifyF, ""); ok || !strings.Contains(out, "FAIL") || len(asked) != n {
		t.Errorf("another key: %v\n%s", ok, out)
	}
	if ok, _, errs := w.run(cmdStop, "yes\n", "tie-f"); !ok || w.things() != "" {
		t.Errorf("stop: %v %q\n%s", ok, w.things(), errs)
	}
	if ok, _, errs := w.run(verifyF, ""); ok || !strings.Contains(errs, "was stopped") {
		t.Errorf("verify after stop: %v\n%s", ok, errs)
	}
}
