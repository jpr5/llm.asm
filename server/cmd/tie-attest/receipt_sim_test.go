//go:build tpmsim

package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/go-tpm/tpm2/transport/simulator"

	"llm-asm/server/internal/attest"
)

// The test binary stands in for tie-attest when scripts/tie runs it.
func TestMain(m *testing.M) {
	if os.Getenv("TIE_ATTEST_TEST_MAIN") != "" {
		main()
		return
	}
	os.Exit(m.Run())
}

// scripts/tie verify --receipt on evidence and receipts of a TPM simulator:
// the options, the output and the exit status.
func TestTieVerifyReceipt(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("no python3")
	}
	tie, _ := filepath.Abs("../../../scripts/tie")
	dir := t.TempDir()
	write := func(name, s string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(s), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	sim, err := simulator.OpenSimulator()
	if err != nil {
		t.Fatal(err)
	}
	d, err := attest.Open(sim, attest.Options{PCR: 15, Arch: "amd64", AllowNoAzure: true, Files: []attest.File{
		{Name: "engine", Path: write("asm-llm", "engine")},
		{Name: "server", Path: write("server", "server")},
		{Name: "manifest", Path: filepath.Join(dir, "none.json"), Optional: true},
		{Name: "model", Path: write("model.gguf", "weights")},
	}})
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	ev, err := d.Evidence([]byte("0123456789abcdef"), nil)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(ev)
	write("evidence.json", string(b)) // dir is what verify --save would have written
	sha := func(s string) string { h := sha256.Sum256([]byte(s)); return hex.EncodeToString(h[:]) }
	plain := `{"spec":"replay-receipt/0","model":{"name":"m","sha256":"` + sha("weights") + `"},"input":{"sha256":"` + sha("request") + `"}}`
	signed := string(d.SignReceipt([]byte(plain)))

	run := func(args ...string) (int, string) {
		c := exec.Command(python, append([]string{tie, "verify"}, args...)...)
		c.Env = append(os.Environ(), "TIE_ATTEST_BIN="+os.Args[0], "TIE_ATTEST_TEST_MAIN=1")
		out, _ := c.CombinedOutput()
		return c.ProcessState.ExitCode(), string(out)
	}
	answer := write("answer.json", `{"choices":[],"receipt":`+signed+`}`)
	request := write("request.json", "request")
	for _, c := range []struct {
		what string
		args []string
		code int
		want string
	}{
		{"an answer", []string{"--receipt", answer, "--evidence", dir, "--request", request, "--allow-no-platform", "--at", "2026-12-22"}, 0, "\nverified\n"},
		{"not tied to hardware", []string{"--receipt", answer, "--evidence", dir}, 1, "FAIL platform report present"},
		{"another platform asked for", []string{"--receipt", answer, "--evidence", dir, "--allow-no-platform", "--attest-platform", "sev-snp"}, 1, "FAIL platform none is an accepted one (sev-snp)"},
		{"changed", []string{"--receipt", write("changed.json", strings.Replace(signed, `"m"`, `"n"`, 1)), "--evidence", dir, "--allow-no-platform"}, 1, "the receipt was changed"},
		{"unsigned", []string{"--receipt", write("plain.json", plain), "--evidence", dir, "--allow-no-platform"}, 1, "the receipt is not signed"},
		{"no evidence given", []string{"--receipt", answer}, 2, "--receipt needs --evidence"},
		{"no evidence there", []string{"--receipt", answer, "--evidence", filepath.Join(dir, "nope")}, 2, "no such file"},
		{"a bad day", []string{"--receipt", answer, "--evidence", dir, "--at", "soon"}, 2, "want YYYY-MM-DD"},
	} {
		if code, out := run(c.args...); code != c.code || !strings.Contains(out, c.want) {
			t.Errorf("%s: exit %d, want %d and %q:\n%s", c.what, code, c.code, c.want, out)
		} else if testing.Verbose() {
			t.Logf("%s: exit %d\n%s", c.what, code, out)
		}
	}
}
