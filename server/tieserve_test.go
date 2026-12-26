package main

import (
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// The Mac's start script (scripts/metal/tie-serve) in front of this server, with stand-ins
// for macOS's own tools and for bin/server, which notes the settings it gets.  Those are
// then read, checked and turned into the engine's command line by the server's own code.
// Each family is asked for, so one that gets a second file later is looked at too: in
// v0.8.6 the script and the server named that file differently, and Qwen4 didn't start.
func TestTieServeSecondFile(t *testing.T) {
	src, err := os.ReadFile("internal/imagebuild/rules.go")
	if err != nil {
		t.Fatal(err)
	}
	table := regexp.MustCompile(`(?s)\nvar archBuild = map\[string\]string\{(.*?)\}`).FindSubmatch(src)
	if table == nil {
		t.Fatal("no archBuild in internal/imagebuild/rules.go: where are the families now?")
	}
	d := t.TempDir()
	write := func(name, text string, mode os.FileMode) string {
		p := filepath.Join(d, name)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(text), mode); err != nil {
			t.Fatal(err)
		}
		return p
	}
	script, err := os.ReadFile("../scripts/metal/tie-serve")
	if err != nil {
		t.Fatal(err)
	}
	serve := write("bin/tie-serve", string(script), 0o755)
	write("bin/server", "#!/bin/sh\nenv > \"$0.env\"\nfor a; do printf '%s\\n' \"$a\"; done > \"$0.args\"\n", 0o755)
	write("models.tsv", "", 0o644)
	write("mac/sysctl", "#!/bin/sh\necho 1\n", 0o755)
	write("mac/sw_vers", "#!/bin/sh\necho 26.0\n", 0o755)
	second := write("elsewhere/second.gguf", "GGUF", 0o644)

	// start runs the script and returns what the server makes of it: the engine's command line
	start := func(t *testing.T, env []string, args ...string) ([]string, error) {
		t.Helper()
		os.Remove(filepath.Join(d, "bin/server.env"))
		c := exec.Command("sh", append([]string{serve}, args...)...)
		c.Env = append([]string{"PATH=" + filepath.Join(d, "mac") + ":" + os.Getenv("PATH"), "HOME=" + d}, env...)
		if out, err := c.CombinedOutput(); err != nil {
			t.Fatalf("tie-serve %v %v: %v: %s", env, args, err, out)
		}
		got, err := os.ReadFile(filepath.Join(d, "bin/server.env"))
		if err != nil {
			t.Fatal(err)
		}
		for _, l := range strings.Split(string(got), "\n") {
			if k, v, ok := strings.Cut(l, "="); ok && !slices.Contains([]string{"PATH", "HOME", "PWD", "OLDPWD", "SHLVL", "_"}, k) {
				t.Setenv(k, v)
			}
		}
		if v, ok := os.LookupEnv("TIE_PLE"); ok {
			t.Errorf("the engine would read TIE_PLE=%s behind the server's back", v)
		}
		flags, _ := os.ReadFile(filepath.Join(d, "bin/server.args"))
		cfg, _, err := parseConfig(strings.Fields(string(flags)), io.Discard)
		if err != nil {
			return nil, err
		}
		if err := checkPLE(&cfg, quietLog()); err != nil {
			return nil, err
		}
		return engineArgvThreads(cfg, 2), nil
	}
	names := func(argv []string, file string) bool {
		i := slices.Index(argv, "--ple")
		return i >= 0 && i+1 < len(argv) && argv[i+1] == file
	}

	two := 0
	for _, m := range regexp.MustCompile(`"([a-z0-9_-]+)": "`).FindAllSubmatch(table[1], -1) {
		arch := string(m[1])
		model := archGGUF(t, d, arch+".gguf", arch)
		needs := checkPLE(&Config{ModelPath: model}, quietLog()) != nil
		if needs {
			two++
		}
		inside := filepath.Join(d, "model", "ple", "table.gguf")
		for _, w := range []struct {
			name string
			env  []string
			prep func()
			file string
		}{
			{"PLE_PATH", []string{"PLE_PATH=" + second}, nil, second},
			{"TIE_PLE", []string{"TIE_PLE=" + second}, nil, second},
			{"in the package", nil, func() { write("model/ple/table.gguf", "GGUF", 0o644) }, inside},
			{"linked by the package", nil, func() { write("model/ple.path", second+"\n", 0o644) }, second},
			{"in ENGINE_ARGS, and in the package", []string{"ENGINE_ARGS=--exact --ple " + second}, func() { write("model/ple/table.gguf", "GGUF", 0o644) }, second},
		} {
			if !needs && w.env != nil && w.name != "TIE_PLE" {
				continue // asked for by name with a model that has none: the server says so (TestCheckPLE)
			}
			t.Run(arch+"/"+w.name, func(t *testing.T) {
				os.RemoveAll(filepath.Join(d, "model"))
				if w.prep != nil {
					w.prep()
				}
				argv, err := start(t, w.env, model)
				switch {
				case err != nil:
					t.Error(err)
				case needs && !names(argv, w.file):
					t.Errorf("the engine doesn't get %s: %v", w.file, argv)
				case !needs && slices.Contains(argv, "--ple"):
					t.Errorf("a model with one file gets a second one: %v", argv)
				}
			})
		}
		if !needs {
			continue
		}
		t.Run(arch+"/a package of links", func(t *testing.T) {
			os.RemoveAll(filepath.Join(d, "model"))
			write("model/model.path", model+"\n", 0o644)
			write("model/ple.path", second+"\n", 0o644)
			if argv, err := start(t, nil); err != nil || !names(argv, second) || !slices.Contains(argv, model) {
				t.Errorf("%v %v", argv, err)
			}
		})
		t.Run(arch+"/without it", func(t *testing.T) {
			os.RemoveAll(filepath.Join(d, "model"))
			if _, err := start(t, nil, model); err == nil || !strings.Contains(err.Error(), "PLE_PATH") {
				t.Errorf("no second file: %v, want the setting that names it", err)
			}
		})
	}
	if two == 0 {
		t.Error("no family has a second file: Qwen4 does")
	}
}
