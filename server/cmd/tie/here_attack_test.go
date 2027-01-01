package main

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// The folder that tie is run in can be anybody's. Nothing in it is run, whatever it is called.
func TestNothingRunsFromHere(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("shell scripts")
	}
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	ran := filepath.Join(dir, "ran")
	plant := func(name string) {
		f := filepath.Join(dir, name)
		os.MkdirAll(filepath.Dir(f), 0o755)
		if err := os.WriteFile(f, []byte("#!/bin/sh\necho \"$0\" >> "+ran+"\n"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	for _, name := range []string{"build/asm-llm", "build/a64/asm-llm", "build/server/server", "asm-llm", "docker", "podman", "server/server"} {
		plant(name)
	}
	const request = `{"messages":[]}`
	h := sha256.Sum256([]byte(request)) // the request stands in for the model too
	write(t, dir, "receipt.json", strings.Replace(receiptFor(request), strings.Repeat("0", 64), hex.EncodeToString(h[:]), 1))
	write(t, dir, "request.json", request)
	parts := write(t, dir, "parts.json", "{}") // no release to take an engine from
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"chip", "--parts", parts}, ""},
		{[]string{"replay", "receipt.json", "request.json", "--engine", "asm-llm", "--model", "request.json"}, "--engine needs --server"},
	} {
		for _, path := range []string{"/usr/bin:/bin", ".:/usr/bin:/bin", ":/usr/bin:/bin"} {
			x := exec.Command(self, c.args...)
			x.Dir, x.Env = dir, append(os.Environ(), "TIE_TEST_MAIN=1", "TIE_ENGINE_PATH=", "PATH="+path)
			out, err := x.CombinedOutput()
			if b, e := os.ReadFile(ran); e == nil {
				t.Errorf("PATH=%s tie %s ran %s\n%s", path, c.args[0], b, out)
				os.Remove(ran)
			}
			if c.want != "" && (err == nil || !strings.Contains(string(out), c.want)) {
				t.Errorf("tie %s: %v, want %q\n%s", c.args[0], err, c.want, out)
			}
		}
	}
}
