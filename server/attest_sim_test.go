//go:build tpmsim && attest

package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/go-tpm/tpm2/transport"
	"github.com/google/go-tpm/tpm2/transport/simulator"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/verify"
)

// keepOpen: the simulator outlives one server start.
type keepOpen struct{ transport.TPMCloser }

func (keepOpen) Close() error { return nil }

// The HTTP path end to end on the TPM simulator, over TLS: the server
// measures its certificate's key at start; evidence from GET
// /v1/attestation verifies and its tls event is the key the client's
// connection was made with. An answer carries a receipt when asked for one,
// signed by the key the evidence names.
func TestAttestationHTTPSim(t *testing.T) {
	dir := t.TempDir()
	write := func(name, s string) string {
		p := filepath.Join(dir, name)
		os.WriteFile(p, []byte(s), 0o644)
		return p
	}
	eng := newFake("Hel", "lo")
	eng.prompt = []uint32{7, 8, 9}
	f := startTLS(t, eng, func(c *Config) {
		c.EnginePath = write("asm-llm", "engine")
		c.ModelPath = write("model.asmbin", "weights")
		c.PLEPath = write("ple.gguf", "table")
		c.BuildManifest = filepath.Join(dir, "none.json")
		c.Attest, c.AttestPCR, c.PromptMode = true, 15, "exact"
	}, nil)
	leaf := f.reloader.pinKey()
	if !bytes.Equal(attest.TLSKeyDigest(leaf), tlsKeyDigest(leaf)) {
		t.Fatal("the server and the attest package digest the TLS key differently")
	}
	files := attestFiles(f.cfg, leaf)
	if last := files[len(files)-1]; last.Name != "tls" || last.Path != f.cfg.TLSCert {
		t.Fatalf("files: %+v", files)
	}
	if files[4].Name != "ple" || files[4].Path != f.cfg.PLEPath {
		t.Fatalf("the PLE table is not measured after the model: %+v", files)
	}
	sim, err := simulator.OpenSimulator()
	if err != nil {
		t.Fatal(err)
	}
	defer sim.Close()
	opt := attest.Options{PCR: 15, Files: files, Arch: "amd64", Mode: "exact", AllowNoAzure: true}
	d, err := attest.Open(keepOpen{sim}, opt)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	f.srv.att = d
	c := f.client(false, nil)
	defer closeIdle(c)

	for _, q := range []string{strings.Repeat("ab", 15), strings.Repeat("ab", 65), strings.Repeat("ab", 79), strings.Repeat("ab", 32) + "&receipt=" + strings.Repeat("ab", 32)} {
		if r, _ := c.Get(f.url + "/v1/attestation?nonce=" + q); r.StatusCode != http.StatusBadRequest {
			t.Errorf("%s: %s", q, r.Status)
		}
	}
	if r, _ := c.Get(f.url + "/v1/attestation?nonce=abcd"); r.StatusCode != http.StatusBadRequest {
		t.Fatalf("short nonce: %d", r.StatusCode)
	}
	nonce := []byte("0123456789abcdef0123456789abcdef")
	r, err := c.Get(f.url + "/v1/attestation?nonce=" + hex.EncodeToString(nonce))
	if err != nil || r.StatusCode != http.StatusOK {
		t.Fatalf("attestation: %v %v", err, r)
	}
	var ev attest.Evidence
	if err := json.NewDecoder(r.Body).Decode(&ev); err != nil {
		t.Fatal(err)
	}
	peer := hex.EncodeToString(attest.TLSKeyDigest(r.TLS.PeerCertificates[0]))
	sha := func(s string) string { h := sha256.Sum256([]byte(s)); return hex.EncodeToString(h[:]) }
	anySim := verify.Expect{AllowNoPlatform: true, ModelSHA256: sha("weights"), FileSHA256: map[string]string{"ple": sha("table")}} // no manifest names them
	exp := anySim
	exp.Nonce, exp.TLSKey = nonce, peer
	res := verify.Verify(&ev, exp)
	if !res.OK() {
		t.Fatalf("evidence: %+v", res.Checks)
	}
	exp.TLSKey = strings.Repeat("ab", 32)
	if verify.Verify(&ev, exp).OK() {
		t.Fatal("evidence verified against another TLS key")
	}

	for _, body := range []string{
		`{"messages":[{"role":"user","content":"hi"}],"max_tokens":4}`,
		`{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"stream":true}`,
	} {
		resp, err := c.Post(f.url+"/v1/chat/completions", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		var buf bytes.Buffer
		buf.ReadFrom(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK || strings.Contains(buf.String(), "receipt") {
			t.Fatalf("%d %s", resp.StatusCode, buf.String())
		}
	}

	// the same requests asking for a receipt; then the server's next start
	d2, err := attest.Open(keepOpen{sim}, opt)
	if err != nil {
		t.Fatal(err)
	}
	defer d2.Close()
	next, err := d2.Evidence(nonce, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, body := range []string{
		`{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"receipt":true}`,
		`{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"receipt":true,"stream":true}`,
	} {
		resp, err := c.Post(f.url+"/v1/chat/completions", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		var buf bytes.Buffer
		buf.ReadFrom(resp.Body)
		resp.Body.Close()
		answer := buf.Bytes()
		if strings.Contains(body, "stream") { // the chunk before [DONE]
			ev := strings.Split(strings.TrimSpace(buf.String()), "\n\n")
			answer = []byte(strings.TrimPrefix(ev[len(ev)-2], "data: "))
		}
		if r := verify.VerifyReceipt(answer, []byte(body), &ev, anySim); !r.OK() {
			t.Fatalf("receipt: %+v\n%s", r.Checks, answer)
		}
		if verify.VerifyReceipt(answer, []byte(body), next, anySim).OK() {
			t.Fatal("the receipt verified against another start's evidence")
		}
	}
}

// The secret of whoever started the machine is measured with the TLS key, after it.
func TestAttestMachineSecret(t *testing.T) {
	f := startTLS(t, newFake("x"), nil, nil)
	leaf := f.reloader.pinKey()
	cfg := f.cfg
	cfg.EnginePath, cfg.ModelPath, cfg.AttestMachine = os.Args[0], os.Args[0], bytes.Repeat([]byte{3}, 32)
	files := attestFiles(cfg, leaf)
	last := files[len(files)-1]
	if last.Name != attest.MachineEvent || files[len(files)-2].Name != "tls" || !bytes.Equal(last.Digest, attest.MachineBinding(cfg.AttestMachine, attest.TLSKeyDigest(leaf))) {
		t.Fatalf("%+v", files)
	}
	sim, err := simulator.OpenSimulator()
	if err != nil {
		t.Fatal(err)
	}
	d, err := attest.Open(sim, attest.Options{PCR: 15, Files: files, Arch: "amd64", AllowNoAzure: true})
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	f.srv.att = d
	c := f.client(false, nil)
	defer closeIdle(c)
	r, err := c.Get(f.url + "/v1/attestation?nonce=" + strings.Repeat("ab", 32))
	if err != nil {
		t.Fatal(err)
	}
	var ev attest.Evidence
	if err := json.NewDecoder(r.Body).Decode(&ev); err != nil {
		t.Fatal(err)
	}
	exp := verify.Expect{Nonce: bytes.Repeat([]byte{0xab}, 32), AllowNoPlatform: true, MachineSecret: cfg.AttestMachine, ModelSHA256: ev.Events[3].SHA256,
		TLSKey: hex.EncodeToString(attest.TLSKeyDigest(r.TLS.PeerCertificates[0]))}
	if res := verify.Verify(&ev, exp); !res.OK() {
		t.Errorf("%+v", res.Checks)
	}
	exp.MachineSecret = bytes.Repeat([]byte{4}, 32)
	if verify.Verify(&ev, exp).OK() {
		t.Error("another secret passed")
	}
	cfg.AttestMachineFile = filepath.Join(t.TempDir(), "none")
	if _, err := startAttestation(cfg, f.srv.log, leaf); err == nil || !strings.Contains(err.Error(), "none") {
		t.Errorf("a secret that isn't there: %v", err)
	}
}
