package main

import (
	"bytes"
	"encoding/binary"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

const (
	spr  = "processor\t: 0\nvendor_id\t: GenuineIntel\nflags\t\t: fpu sse2 avx2 avx512f avx512dq avx512bw avx512vl avx512_vnni amx_bf16 amx_tile amx_int8\n\nprocessor\t: 1\nflags\t\t: fpu\n"
	zen4 = "processor\t: 0\nvendor_id\t: AuthenticAMD\nflags\t\t: fpu sse2 avx2 avx512f avx512dq avx512bw avx512vl avx512_vnni\n"
	icx  = "processor\t: 0\nvendor_id\t: GenuineIntel\nflags\t\t: fpu sse2 avx2 avx512f avx512dq avx512bw avx512vl avx512_vnni\n"
	nova = "processor\t: 0\nflags\t\t: fpu amx_int8 amx_tile avx2 fma f16c\n" // AMX without AVX-512: the AVX2 fast kernels
	zen3 = "processor\t: 0\nvendor_id\t: AuthenticAMD\nflags\t\t: fpu sse2 avx2 fma f16c\n"
	hsw  = "processor\t: 0\nvendor_id\t: GenuineIntel\nflags\t\t: fpu sse2 avx avx2 fma f16c\n"
	nof  = "processor\t: 0\nvendor_id\t: GenuineIntel\nflags\t\t: fpu sse2 avx avx2\n" // no FMA, F16C
)

func TestChoosePromptMode(t *testing.T) {
	for _, tc := range []struct {
		name, args, run, goarch, cpuinfo string
		exact                            bool
		wantArgs, wantMode, wantWhy      string
	}{
		{"spr", "", "", "amd64", spr, false, "--fast-prompt", "fast-prompt", "AMX-INT8"},
		{"spr keeps other args", "--kernel vnni", "", "amd64", spr, false, "--kernel vnni --fast-prompt", "fast-prompt", "AMX-INT8"},
		{"spr TIE_EXACT", "", "", "amd64", spr, true, "--exact", "exact", "TIE_EXACT"},
		{"spr --exact", "--exact", "", "amd64", spr, false, "--exact", "exact", "TIE_ENGINE_ARGS"},
		{"spr --fast", "--fast", "", "amd64", spr, false, "--fast", "fast", "TIE_ENGINE_ARGS"},
		{"spr --fast-prompt given", "--fast-prompt", "", "amd64", spr, true, "--fast-prompt", "fast-prompt", "TIE_ENGINE_ARGS"},
		{"spr --kernel avx2", "--kernel avx2", "", "amd64", spr, false, "--kernel avx2 --exact", "exact", "TIE_ENGINE_ARGS"},
		{"spr under a runner", "", "qemu-x86_64", "amd64", spr, false, "--exact", "exact", "TIE_ENGINE_RUN set"},
		{"zen4", "", "", "amd64", zen4, false, "--fast-native", "fast-native", "AMD AVX-512 VNNI"},
		{"zen4 keeps other args", "-c 4096", "", "amd64", zen4, false, "-c 4096 --fast-native", "fast-native", "AMD AVX-512 VNNI"},
		{"zen4 --fast-prompt", "--fast-prompt", "", "amd64", zen4, false, "--fast-prompt", "fast-prompt", "TIE_ENGINE_ARGS"},
		{"spr --fast-native", "--fast-native", "", "amd64", spr, false, "--fast-native", "fast-native", "TIE_ENGINE_ARGS"},
		{"arm64 --fast-native", "--fast-native", "", "arm64", "", false, "--fast-native", "fast-native", "TIE_ENGINE_ARGS"},
		{"zen4 TIE_EXACT", "", "", "amd64", zen4, true, "--exact", "exact", "TIE_EXACT"},
		{"zen4 --exact", "--exact", "", "amd64", zen4, false, "--exact", "exact", "TIE_ENGINE_ARGS"},
		{"zen3", "", "", "amd64", zen3, false, "--fast-native", "fast-native", "AVX2, no AVX-512 VNNI"},
		{"zen3 TIE_EXACT", "", "", "amd64", zen3, true, "--exact", "exact", "TIE_EXACT"},
		{"zen3 --kernel avx2", "--kernel avx2", "", "amd64", zen3, false, "--kernel avx2 --exact", "exact", "TIE_ENGINE_ARGS"},
		{"haswell", "", "", "amd64", hsw, false, "--fast-native", "fast-native", "AVX2, no AVX-512 VNNI"},
		{"avx2 without fma", "", "", "amd64", nof, false, "--exact", "exact", "no fast mode measured on this CPU"},
		{"ice lake", "", "", "amd64", icx, false, "--exact", "exact", "no fast mode measured on this CPU"},
		{"amx without avx-512", "", "", "amd64", nova, false, "--fast-native", "fast-native", "AVX2, no AVX-512 VNNI"},
		{"no cpuinfo", "", "", "amd64", "", false, "--exact", "exact", "no fast mode measured on this CPU"},
		{"arm64", "", "", "arm64", "", false, "--fast", "fast", "arm64"},
		{"arm64 keeps other args", "-c 4096", "", "arm64", "", false, "-c 4096 --fast", "fast", "arm64"},
		{"arm64 TIE_EXACT", "", "", "arm64", "", true, "--exact", "exact", "TIE_EXACT"},
		{"arm64 --exact", "--exact", "", "arm64", "", false, "--exact", "exact", "TIE_ENGINE_ARGS"},
		{"arm64 --exact-q6", "--exact-q6", "", "arm64", "", false, "--exact-q6", "exact", "TIE_ENGINE_ARGS"},
		{"arm64 --fast-prompt", "--fast-prompt", "", "arm64", "", false, "--fast-prompt", "fast-prompt", "TIE_ENGINE_ARGS"},
		{"arm64 under a runner", "", "qemu-aarch64", "arm64", "", false, "--exact", "exact", "TIE_ENGINE_RUN set"},
		{"riscv64", "", "", "riscv64", "", false, "--exact", "exact", "not x86-64 or arm64"},
	} {
		c := Config{EngineArgs: tc.args, EngineRun: tc.run, Exact: tc.exact}
		args, mode, why := choosePromptMode(c, tc.goarch, tc.cpuinfo)
		if args != tc.wantArgs || mode != tc.wantMode || why != tc.wantWhy {
			t.Errorf("%s: got %q %q %q, want %q %q %q", tc.name, args, mode, why, tc.wantArgs, tc.wantMode, tc.wantWhy)
		}
	}
}

// An image with a default mode of its own (the GPU container): the CPU does not
// matter, and TIE_EXACT=1 or a mode flag in TIE_ENGINE_ARGS wins over the default.
func TestDefaultMode(t *testing.T) {
	for _, tc := range []struct {
		name, args                  string
		exact                       bool
		wantArgs, wantMode, wantWhy string
	}{
		{"nothing said", "", false, "--fast", "fast", "TIE_ENGINE_DEFAULT_MODE"},
		{"other args", "--gpu-options chunk=64", false, "--gpu-options chunk=64 --fast", "fast", "TIE_ENGINE_DEFAULT_MODE"},
		{"TIE_EXACT", "", true, "--exact", "exact", "TIE_EXACT"},
		{"TIE_EXACT and other args", "--gpu-options chunk=64", true, "--gpu-options chunk=64 --exact", "exact", "TIE_EXACT"},
		{"--exact", "--exact", false, "--exact", "exact", "TIE_ENGINE_ARGS"},
		{"both", "--exact", true, "--exact", "exact", "TIE_ENGINE_ARGS"},
		{"--fast", "--fast", false, "--fast", "fast", "TIE_ENGINE_ARGS"},
	} {
		for _, cpu := range []string{spr, zen4, zen3, icx, ""} {
			c := Config{EngineArgs: tc.args, Exact: tc.exact, DefaultMode: "fast"}
			args, mode, why := choosePromptMode(c, "amd64", cpu)
			if args != tc.wantArgs || mode != tc.wantMode || why != tc.wantWhy {
				t.Errorf("%s: got %q %q %q, want %q %q %q", tc.name, args, mode, why, tc.wantArgs, tc.wantMode, tc.wantWhy)
			}
		}
	}
	t.Setenv("TIE_ENGINE_DEFAULT_MODE", "fast")
	if c, _, err := parseConfig(nil, io.Discard); err != nil || c.DefaultMode != "fast" {
		t.Fatalf("TIE_ENGINE_DEFAULT_MODE=fast: %q %v", c.DefaultMode, err)
	}
	for _, bad := range []string{"quick", "fast --exact"} {
		t.Setenv("TIE_ENGINE_DEFAULT_MODE", bad)
		if _, _, err := parseConfig(nil, io.Discard); err == nil {
			t.Errorf("TIE_ENGINE_DEFAULT_MODE=%q was taken", bad)
		}
	}
}

func TestExactFlagAndEnv(t *testing.T) {
	t.Setenv("TIE_EXACT", "1")
	c, _, err := parseConfig(nil, io.Discard)
	if err != nil || !c.Exact {
		t.Fatalf("TIE_EXACT=1: exact %v err %v", c.Exact, err)
	}
	t.Setenv("TIE_EXACT", "0")
	if c, _, err = parseConfig(nil, io.Discard); err != nil || c.Exact {
		t.Fatalf("TIE_EXACT=0: exact %v err %v", c.Exact, err)
	}
	if c, _, err = parseConfig([]string{"-exact"}, io.Discard); err != nil || !c.Exact {
		t.Fatalf("-exact: exact %v err %v", c.Exact, err)
	}
}

func writeAsmbin(t *testing.T, version uint32, stride uint64) string {
	t.Helper()
	h := make([]byte, 256)
	copy(h, "ASML")
	binary.LittleEndian.PutUint32(h[4:], version)
	binary.LittleEndian.PutUint64(h[88:], stride)
	p := filepath.Join(t.TempDir(), "m.asmbin")
	if err := os.WriteFile(p, h, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestPromptModeQwen35(t *testing.T) {
	q35 := writeAsmbin(t, 3, 0)      // Qwen3.5 layout (Kev too)
	q3 := writeAsmbin(t, 2, 1<<20)   // Qwen3 Q8_0
	q3q4 := writeAsmbin(t, 3, 1<<20) // Qwen3 with Q4 weights: version 3, uniform stride
	for _, tc := range []struct {
		path, mode, why string
	}{
		{q35, "exact", "Qwen3.5 model"},
		{q3, "fast-prompt", "AMX-INT8"},
		{q3q4, "fast-prompt", "AMX-INT8"},
		{filepath.Join(t.TempDir(), "missing"), "fast-prompt", "AMX-INT8"},
	} {
		_, mode, why := choosePromptMode(Config{ModelPath: tc.path}, "amd64", spr)
		if mode != tc.mode || why != tc.why {
			t.Errorf("%s: got %q %q, want %q %q", tc.path, mode, why, tc.mode, tc.why)
		}
		if tc.why == "AMX-INT8" {
			tc.mode, tc.why = "fast-native", "AMD AVX-512 VNNI"
		}
		if _, mode, why := choosePromptMode(Config{ModelPath: tc.path}, "amd64", zen4); mode != tc.mode || why != tc.why {
			t.Errorf("zen4 %s: got %q %q, want %q %q", tc.path, mode, why, tc.mode, tc.why)
		}
	}
	// a user's --fast-prompt still wins on Qwen3.5
	if _, mode, _ := choosePromptMode(Config{ModelPath: q35, EngineArgs: "--fast-prompt"}, "amd64", spr); mode != "fast-prompt" {
		t.Errorf("TIE_ENGINE_ARGS --fast-prompt on Qwen3.5: %q", mode)
	}
}

// The mode that the server picks by itself is one that the engine starts in, if there is one: refused in the image's
// default mode, the engine gets exact mode, and what the server says of itself is exact mode's. Where neither starts, both
// reasons are said. A mode that somebody named stays. (test_real_headers.py has the engine's half for every model and
// card: a start that it refuses ends with engineRefused's status and a reason.)
func TestDefaultModeThatStarts(t *testing.T) {
	model := writeAsmbin(t, 2, 1<<20)
	for _, tc := range []struct {
		name, refuses, set string
		mode               string // the running server's; "": it ends
		says               []string
	}{
		{"fast starts", "none", "", "fast", nil},
		{"fast refused", "fast", "", "exact", []string{"starting it in exact mode", "no kernels in fast mode"}},
		{"both refused", "fast,exact", "", "", []string{"no kernels in fast mode", "neither mode", "no kernels in exact mode"}},
		{"asked for fast", "fast", "TIE_ENGINE_ARGS=--fast", "", []string{"no kernels in fast mode"}},
		{"asked for exact", "exact", "TIE_EXACT=1", "", []string{"no kernels in exact mode"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			engine := filepath.Join(dir, "engine")
			if err := os.WriteFile(engine, []byte("#!/bin/sh\nFAKE_WORKER=mode:"+tc.refuses+" exec '"+os.Args[0]+"' \"$@\"\n"), 0o755); err != nil {
				t.Fatal(err)
			}
			ln, err := net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatal(err)
			}
			addr := ln.Addr().String()
			ln.Close()
			cmd := exec.Command(os.Args[0])
			cmd.Env = []string{"PATH=" + os.Getenv("PATH"), "AS_SERVER=1", "TIE_LISTEN=" + addr, "TIE_NO_API_KEY=1", "TIE_ENGINE_PATH=" + engine, "TIE_MODEL_PATH=" + model,
				"TIE_ENGINE_DEFAULT_MODE=fast", "TIE_WORKERS=1", "TIE_SLOTS=1", tc.set}
			var out bytes.Buffer
			cmd.Stdout, cmd.Stderr = &out, &out
			if err := cmd.Start(); err != nil {
				t.Fatal(err)
			}
			ended := make(chan error, 1)
			go func() { ended <- cmd.Wait() }()
			mode, over := "", false
			for end := time.Now().Add(30 * time.Second); mode == "" && !over && time.Now().Before(end); time.Sleep(10 * time.Millisecond) {
				select {
				case <-ended:
					over = true
				default:
					if r, err := http.Get("http://" + addr + "/readyz"); err == nil {
						r.Body.Close()
						if r.StatusCode == 200 {
							mode = modeOf(t, "http://"+addr)
						}
					}
				}
			}
			if !over {
				cmd.Process.Signal(os.Interrupt)
				<-ended
			}
			if mode != tc.mode || over != (tc.mode == "") {
				t.Errorf("mode %q, want %q; ended %v\n%s", mode, tc.mode, over, out.String())
			}
			for _, s := range tc.says {
				if !strings.Contains(out.String(), s) {
					t.Errorf("not said: %q\n%s", s, out.String())
				}
			}
			if tc.set != "" && strings.Contains(out.String(), "starting it in exact mode") {
				t.Errorf("another mode than the one asked for\n%s", out.String())
			}
		})
	}
}

// modeOf is the mode that a running server's metrics name.
func modeOf(t *testing.T, url string) string {
	r, err := http.Get(url + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	b, _ := io.ReadAll(r.Body)
	_, rest, _ := strings.Cut(string(b), `asmllm_prompt_mode{mode="`)
	mode, _, _ := strings.Cut(rest, `"`)
	return mode
}
