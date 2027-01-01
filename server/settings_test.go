package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// TestSettingsOfNobody: the server says which TIE_ names nobody reads, before it stops or goes on, never with their values;
// and a name without TIE_ is nothing to it.
func TestSettingsOfNobody(t *testing.T) {
	if _, err := exec.LookPath("go"); err != nil {
		t.Skip("no go here")
	}
	program := filepath.Join(t.TempDir(), "server")
	if out, err := exec.Command("go", "build", "-o", program, ".").CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	stops := "TIE_STEER=" + filepath.Join(t.TempDir(), "none.gguf") // (behind the settings, before an engine)
	for _, c := range []struct {
		name      string
		env       []string
		code      int
		says, not string // not: what mustn't be there
	}{
		{"a misspelled key", []string{"TIE_API_KYE=the-secret"}, 2, "nothing of TIE reads TIE_API_KYE:", "the-secret"},
		{"a setting that is refused", []string{"TIE_SLOT=4", "TIE_SLOTS=99"}, 2, "nothing of TIE reads TIE_SLOT:", "TIE_SLOTS,"},
		{"one that goes on", []string{"TIE_SLOT=the-secret", "TIE_NO_API_KEY=1", "TIE_STEERING=1", stops}, 1, `level=WARN msg="nothing of TIE reads TIE_SLOT:`, "the-secret"},
		{"none", []string{"TIE_SLOTS=4", "TIE_NO_API_KEY=1", "TIE_STEERING=1", stops}, 1, "steering: the server does not start", "nothing of TIE reads"},
		{"without TIE_", []string{"NO_API" + "_KEY=1", "API" + "_KEY=x"}, 2, "no token is set", "nothing of TIE reads"},
	} {
		t.Run(c.name, func(t *testing.T) {
			x := exec.CommandContext(t.Context(), program)
			x.Env = append([]string{"PATH=" + os.Getenv("PATH"), "TIE_ENGINE_STARTUP_TIMEOUT=1s", "TIE_LISTEN=127.0.0.1:0"}, c.env...)
			out, _ := x.CombinedOutput()
			if x.ProcessState.ExitCode() != c.code || !strings.Contains(string(out), c.says) || strings.Contains(string(out), c.not) {
				t.Errorf("exit %d, want %d and %q, without %q:\n%s", x.ProcessState.ExitCode(), c.code, c.says, c.not, out)
			}
		})
	}
}
