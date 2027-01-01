//go:build tpmsim

package main

// tie start to the end, and tie verify NAME, with a server that attests on a TPM
// simulator behind the stand-ins of start_test.go.

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"slices"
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

	// what answers: the machine that was started, or somebody on the way to it
	var d *attest.Device
	var open func(secret, key []byte) *attest.Device
	var mu sync.Mutex
	var asked []string
	lie, tokens, refuse := "", 0, false
	h := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		if r.URL.Path == "/readyz" {
			if r.Header.Get("Authorization") != "" {
				t.Error("the token was sent before the server was up")
			}
			return
		}
		s, err := load("tie-f")
		if err != nil {
			t.Error(err)
		}
		sent := r.Header.Get("Authorization") != ""
		if sent {
			tokens++
		}
		if r.URL.Path == "/v1/attestation" && sent {
			t.Error("the token was sent before the check")
		}
		if r.URL.Path != "/v1/attestation" && r.Header.Get("Authorization") != "Bearer "+s.Token || refuse {
			http.Error(w, "no", http.StatusUnauthorized)
			return
		}
		switch r.URL.Path {
		case "/v1/attestation":
			if d == nil {
				secret, _ := hex.DecodeString(s.Secret)
				d = open(secret, nil)
			}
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
	}}
	open = func(secret, key []byte) *attest.Device { // key: the server's, when it is not the connection's
		o := opt
		if key == nil {
			key = cl.peer
		}
		o.Files = append(slices.Clone(o.Files), attest.File{Name: "tls", Digest: key})
		if secret != nil {
			o.Files = append(o.Files, attest.File{Name: attest.MachineEvent, Digest: attest.MachineBinding(secret, key)})
		}
		d, err := attest.Open(keepOpen{sim}, o)
		if err != nil {
			t.Fatal(err)
		}
		return d
	}
	defer func() { d.Close() }()
	t.Setenv("TIE_API_KEY", "of another server")

	// on Google Cloud: the simulator's evidence names no machine, as Azure's does
	args := w.own("google", "--yes", "--account", "test-project", "--name", "tie-f", "--server-sha256", sha("server"), "--ask", `What is "it"?`)
	ok, out, errs := w.run(cmdStart, "", args...)
	if !ok || !strings.Contains(w.things(), "instances~tie-f") {
		t.Fatalf("start: %v, there is %q\n%s%s", ok, w.things(), out, errs)
	}
	wants(t, "start", out, `Q: What is "it"?`, "A: A VM.\n       ok   x\\x1b[2J\n", "The server: ", "The answer: ", "whoever has root in the VM can make it say so", "It is the VM that was started here", "Google Cloud project test-project", "tie stop tie-f", "about $0.10 an hour")
	s, err := load("tie-f")
	if err != nil {
		t.Fatal(err)
	}
	if tokens != 1 {
		t.Errorf("the token was sent %d times, and the question needs it once", tokens)
	}
	said := out + errs + w.log()
	for _, x := range []string{s.Token, s.Secret} {
		if len(x) < 48 || strings.Contains(said, x) {
			t.Errorf("%q was printed, or given to a tool on its command line", x)
		}
	}
	if st, err := os.Stat(filepath.Join(w.home, "tie-f", "server.json")); err != nil || runtime.GOOS != "windows" && st.Mode().Perm() != 0o600 {
		t.Errorf("server.json: %v %v", st.Mode(), err)
	}
	kept, _ := filepath.Glob(filepath.Join(w.home, "tie-f", "check-*"))
	if len(kept) != 1 {
		t.Fatalf("kept: %v", kept)
	}
	// what was kept checks again, without the server
	ok, o, e := w.run(cmdVerify, "", "--receipt", filepath.Join(kept[0], "answer.json"), "--evidence", filepath.Join(kept[0], "evidence"),
		"--request", filepath.Join(kept[0], "request.json"), "--manifest", w.build, "--allow-no-platform", "--machine-secret", filepath.Join(w.home, "tie-f", "server.json"))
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
	saveServer(s)
	if ok, out, _ := w.run(verifyF, ""); ok || !strings.Contains(out, "FAIL measured server") || len(asked) != n {
		t.Errorf("another server program: %v\n%s", ok, out)
	}
	s.ServerSHA256 = sha("server")
	saveServer(s)

	// Somebody on the way, with the connection's key (cl.peer) and a genuine machine of
	// their own that measures the very same files. They get neither the question nor the token.
	secret, _ := hex.DecodeString(s.Secret)
	ours := bytes.Repeat([]byte{7}, 32) // the key of the machine that was started
	theirs := func(machine []byte) *attest.Device {
		o := opt
		o.Files = append(slices.Clone(o.Files), attest.File{Name: "tls", Digest: cl.peer}, attest.File{Name: attest.MachineEvent, Digest: machine})
		d, err := attest.Open(keepOpen{sim}, o)
		if err != nil {
			t.Fatal(err)
		}
		return d
	}
	for _, c := range []struct {
		what   string
		device func() *attest.Device
		want   string
	}{
		{"evidence of the real one, passed on", func() *attest.Device { return open(secret, ours) }, "FAIL measured TLS key is the one this connection was made with"},
		{"a machine of their own", func() *attest.Device { return open(nil, nil) }, "the server says nothing on that"},
		{"one with a secret of their own", func() *attest.Device { return open(ours, nil) }, "FAIL the machine has the secret that it was started with"},
		{"one that says what the real one says", func() *attest.Device { return theirs(attest.MachineBinding(secret, ours)) }, "FAIL the machine has the secret that it was started with"},
	} {
		before := tokens
		next := c.device()
		mu.Lock()
		d.Close()
		d = next
		mu.Unlock()
		if ok, out, errs := w.run(verifyF, ""); ok || !strings.Contains(out, c.want) || strings.Contains(out, "was started here is") || len(asked) != n || tokens != before {
			t.Errorf("%s: %v, the token was sent %d times\n%s%s", c.what, ok, tokens-before, out, errs)
		}
	}
	refuse = true // asking for the token doesn't get it
	before := tokens
	if ok, _, errs := w.run(verifyF, ""); ok || !strings.Contains(errs, "is not sent to a server that hasn't been checked") || tokens != before {
		t.Errorf("a server that wants the token first: %v\n%s", ok, errs)
	}
	refuse = false
	mu.Lock()
	d.Close()
	d = open(secret, nil)
	mu.Unlock()
	if ok, out, errs := w.run(verifyF, ""); !ok {
		t.Errorf("the machine itself again: %s%s", out, errs)
	}
	// another computer doesn't have the secret
	kept0 := filepath.Join(w.home, "tie-f")
	os.Rename(kept0, kept0+"-elsewhere")
	if ok, _, errs := w.run(verifyF, ""); ok || !strings.Contains(errs, "check it there") {
		t.Errorf("another computer: %v %s", ok, errs)
	}
	os.Rename(kept0+"-elsewhere", kept0)
	if ok, _, errs := w.run(cmdStop, "yes\n", "tie-f"); !ok || w.things() != "" {
		t.Errorf("stop: %v %q\n%s", ok, w.things(), errs)
	}
	if ok, _, errs := w.run(verifyF, ""); ok || !strings.Contains(errs, "was stopped") {
		t.Errorf("verify after stop: %v\n%s", ok, errs)
	}
}
