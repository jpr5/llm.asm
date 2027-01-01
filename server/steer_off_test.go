//go:build nosteer

package main

import (
	"io"
	"log/slog"
	"os"
	"os/exec"
	"strings"
	"testing"
)

// A server without the module says so to whoever wants it to steer, and stops; with TIE_STEERING=0, or without a setting, it starts.
func TestNoSteer(t *testing.T) {
	for _, c := range []struct {
		says string
		args []string
	}{{"", nil}, {"", []string{"-steering", "0"}}, {"", []string{"-steering", "0", "-steer", "/x"}}, {"TIE_STEERING=1", []string{"-steering", "1"}}, {"TIE_STEER (", []string{"-steering", "1", "-steer", "/x"}},
		{"TIE_STEER (", []string{"-steer", "/x"}}, {"TIE_STEER_DIR (", []string{"-steer-dir", "/x"}}, {"TIE_STEER_MAX (", []string{"-steer-max", "1"}}} {
		cfg, _, err := parseConfig(c.args, io.Discard)
		if err != nil {
			t.Fatal(err)
		}
		err = checkSteer(&cfg, slog.New(slog.NewTextHandler(io.Discard, nil)))
		if c.says == "" && err != nil || c.says != "" && (err == nil || !strings.HasPrefix(err.Error(), c.says) || !strings.Contains(err.Error(), "built without steering: tie build --steering")) || cfg.steering != nil {
			t.Errorf("%q: %v", c.args, err)
		}
	}
}

// An image without the module stops where its LLM.CFG wants steering; its requests are answered as the server without it does.
func TestAnswerAsmNoSteer(t *testing.T) {
	cmds := os.Getenv("ANSWER_DRV")
	if cmds == "" {
		t.Skip("ANSWER_DRV is not set")
	}
	for _, cmd := range strings.Split(cmds, ";") {
		for _, c := range []struct {
			says string
			cfg  []string
		}{{"", nil}, {"", []string{"ANSWER_STEERING=0"}}, {"", []string{"ANSWER_STEERING=0", "ANSWER_STEER=x"}}, {"built without steering: tie build --steering", []string{"ANSWER_STEERING=1", "ANSWER_STEER=x"}},
			{"built without steering", []string{"ANSWER_STEERING=1"}}, {"built without steering", []string{"ANSWER_STEER=x"}}, {"built without steering", []string{"ANSWER_STEER_SHA=ab"}}, {"0 or 1", []string{"ANSWER_STEERING=2"}}} {
			f := strings.Fields(cmd)
			run := exec.Command(f[0], append(f[1:], "m", strings.Repeat("0", 64), "1.2.3", "abc", "f16")...)
			run.Env = append(os.Environ(), c.cfg...)
			out, err := run.CombinedOutput()
			if stopped := run.ProcessState.ExitCode() == 17; stopped != (c.says != "") || !strings.Contains(string(out), c.says) {
				t.Errorf("%s %q: %v, %q; want %q", f[0], c.cfg, err, out, c.says)
			}
		}
	}
}

func chooseNone(*Config) {}

const steersNone = `null`
