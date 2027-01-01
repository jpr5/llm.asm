package main

import (
	"bytes"
	"os"
	"os/exec"
	"strings"
	"testing"
)

// What a command prints is often kept in a file: when it can't be written, the command says so and doesn't end with 0.
func TestOutputThatIsLost(t *testing.T) {
	closed, err := os.Open(os.DevNull) // (for reading: every write to it fails, as on a full disk, on every system)
	if err != nil {
		t.Fatal(err)
	}
	defer closed.Close()
	for _, args := range [][]string{{"version"}, {"offline", "--evidence", testdata + "aws-snp-evidence.json", "--nonce", nonceOf(t, "aws-snp"), "--at", "2026-12-09"}} {
		var said bytes.Buffer
		c := exec.Command(os.Args[0], args...)
		c.Env = append(os.Environ(), "TIE_TEST_MAIN=1", "TIE_API_KEY=")
		c.Stdout, c.Stderr = closed, &said
		c.Run()
		if c.ProcessState.ExitCode() != 1 || !strings.Contains(said.String(), "cut short or missing") {
			t.Errorf("%s: exit %d, %q", args[0], c.ProcessState.ExitCode(), said.String())
		}
		if code, out := runWith(t, os.Args[0], args...); code != 0 || strings.Contains(out, "cut short") {
			t.Errorf("%s with room: exit %d, %q", args[0], code, out)
		}
	}
}
