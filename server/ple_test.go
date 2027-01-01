package main

import (
	"bytes"
	"encoding/binary"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"llm-asm/server/internal/modelcrc"
)

// archGGUF: a GGUF file of one key, general.architecture, and these tensors (four numbers each)
func archGGUF(t *testing.T, dir, name, arch string, tensors ...string) string {
	t.Helper()
	le := binary.LittleEndian
	str := func(b []byte, s string) []byte { return append(le.AppendUint64(b, uint64(len(s))), s...) }
	b := append([]byte("GGUF"), le.AppendUint32(nil, 3)...)
	b = le.AppendUint64(b, uint64(len(tensors)))
	b = le.AppendUint64(b, 1)
	b = str(b, "general.architecture")
	b = le.AppendUint32(b, 8)
	b = str(b, arch)
	for i, n := range tensors { // one dimension, a type, a place
		b = le.AppendUint64(le.AppendUint32(le.AppendUint64(le.AppendUint32(str(b, n), 1), 4), 0), uint64(32*i))
	}
	b = append(b, make([]byte, 32+32*len(tensors))...)
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestCheckPLE(t *testing.T) {
	dir := t.TempDir()
	ds := archGGUF(t, dir, "ds.gguf", "deepseek41")
	q4, q35 := archGGUF(t, dir, "q4.gguf", "qwen4exp"), archGGUF(t, dir, "q35.gguf", "qwen35moe")
	parts := archGGUF(t, dir, "ds-00001-of-00002.gguf", "deepseek41")
	archGGUF(t, dir, "ds-00002-of-00002.gguf", "")
	joined := archGGUF(t, dir, "joined.gguf", "deepseek41", "token_embd.weight", "per_layer_token_embd.weight")
	other := archGGUF(t, dir, "other.gguf", "deepseek41", "token_embd.weight", "per_layer_token_embd.weigh")
	q4parts := archGGUF(t, dir, "q4-00001-of-00002.gguf", "qwen4exp")
	archGGUF(t, dir, "q4-00002-of-00002.gguf", "")
	q4joined := archGGUF(t, dir, "q4joined.gguf", "qwen4exp", "token_embd.weight", "per_layer_token_embd.weight")
	q4other := archGGUF(t, dir, "q4other.gguf", "qwen4exp", "token_embd.weight", "per_layer_token_embd.weigh")
	asm := filepath.Join(dir, "m.asmbin")
	os.WriteFile(asm, []byte("ASML"), 0o644)
	for _, c := range []struct {
		name string
		cfg  Config
		err  string // "": accepted
		sl   int
	}{
		{"with its table", Config{ModelPath: q4, PLEPath: "/t", Slots: 4}, "", 1},
		{"no table", Config{ModelPath: q4, Slots: 4}, "TIE_PLE_PATH", 0},
		{"with a draft", Config{ModelPath: q4, PLEPath: "/t", DraftModel: "/d"}, "TIE_DRAFT_MODEL_PATH", 0},
		{"DeepSeek with its table", Config{ModelPath: ds, PLEPath: "/t", Slots: 4}, "", 1},
		{"DeepSeek, no table", Config{ModelPath: ds, Slots: 4}, "this DeepSeek V4.1 model needs its PLE table", 0},
		{"DeepSeek, no table inside", Config{ModelPath: other, Slots: 4}, "needs its PLE table", 0},
		{"DeepSeek with a draft", Config{ModelPath: ds, PLEPath: "/t", DraftModel: "/d"}, "TIE_DRAFT_MODEL_PATH", 0},
		{"DeepSeek in several files", Config{ModelPath: parts, Slots: 4}, "", 1},
		{"DeepSeek with its table inside", Config{ModelPath: joined, Slots: 4}, "", 1},
		{"Qwen4, no table inside", Config{ModelPath: q4other, Slots: 4}, "needs its PLE table", 0},
		{"Qwen4 in several files", Config{ModelPath: q4parts, Slots: 4}, "", 1},
		{"Qwen4 with its table inside", Config{ModelPath: q4joined, Slots: 4}, "", 1},
		{"another GGUF", Config{ModelPath: q35, PLEPath: "/t"}, "qwen4exp", 0},
		{"an .asmbin", Config{ModelPath: asm, PLEPath: "/t"}, "qwen4exp", 0},
		{"another model, no table", Config{ModelPath: q35, Slots: 4}, "", 4},
		{"no model file", Config{ModelPath: filepath.Join(dir, "none"), Slots: 4}, "", 4},
	} {
		err := checkPLE(&c.cfg, quietLog())
		if (err == nil) != (c.err == "") || (err != nil && !strings.Contains(err.Error(), c.err)) {
			t.Errorf("%s: %v, want %q", c.name, err, c.err)
		}
		if err == nil && c.cfg.Slots != c.sl {
			t.Errorf("%s: slots %d, want %d", c.name, c.cfg.Slots, c.sl)
		}
	}
}

// The engine reads the files that the server checks, measures and names in receipts: nothing else can name them to it.
func TestEngineArgsNameNoFile(t *testing.T) {
	for _, set := range []bool{true, false} {
		for args, want := range map[string]string{"--fast -m /models/other.gguf": "TIE_MODEL_PATH", "-m /models/m.gguf": "TIE_MODEL_PATH", "--ple /t": "TIE_PLE_PATH", "--exact\t--ple /t": "TIE_PLE_PATH", "--worker": "TIE_ENGINE_ARGS",
			"--fast": "", "--kv q8 --guess off": "", "": ""} {
			given := []string{"-model", "/models/m.gguf"}
			t.Setenv("TIE_ENGINE_ARGS", "")
			if set {
				given = append(given, "-engine-args", args)
			} else {
				t.Setenv("TIE_ENGINE_ARGS", args)
			}
			_, _, err := parseConfig(given, io.Discard)
			if (err == nil) != (want == "") || err != nil && !strings.Contains(err.Error(), want) {
				t.Errorf("%q: %v, want %q", args, err, want)
			}
		}
	}
}

func TestPLEEngineArgs(t *testing.T) {
	t.Setenv("TIE_PLE_PATH", "/models/ple.gguf")
	c, _, err := parseConfig([]string{"-model", "/models/m.gguf", "-engine-args", "--fast"}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	argv := engineArgvThreads(c, 2)
	if i := slices.Index(argv, "--ple"); i < 0 || argv[i+1] != "/models/ple.gguf" || argv[len(argv)-1] != "--worker" {
		t.Fatalf("argv %v", argv)
	}
	if argv := engineArgvModel(c, "/models/draft.gguf", 2); slices.Contains(argv, "--ple") {
		t.Fatalf("draft engine: %v", argv)
	}
	if c, _, _ = parseConfig([]string{"-ple", ""}, io.Discard); slices.Contains(engineArgvThreads(c, 2), "--ple") {
		t.Fatal("--ple without a table")
	}
}

func TestCheckModelsPLE(t *testing.T) {
	dir := t.TempDir()
	model, ple := filepath.Join(dir, "m.gguf"), filepath.Join(dir, "p.gguf")
	data := bytes.Repeat([]byte("rows "), 50000)
	for _, f := range []string{model, ple} {
		os.WriteFile(f, data, 0o644)
	}
	s, _ := modelcrc.Build(model, 0)
	modelcrc.WriteFile(model+modelcrc.Suffix, s)
	cfg := Config{ModelPath: model, PLEPath: ple, Verify: true}
	if r, err := checkModels(cfg, quietLog()); r != modelcrc.Unverified || err != nil {
		t.Fatalf("table without a check file: %v %v", r, err)
	}
	modelcrc.WriteFile(ple+modelcrc.Suffix, s)
	if r, err := checkModels(cfg, quietLog()); r != modelcrc.Verified || err != nil {
		t.Fatalf("both checked: %v %v", r, err)
	}
	data[1000] ^= 1
	os.WriteFile(ple, data, 0o644)
	if _, err := checkModels(cfg, quietLog()); err == nil || !strings.Contains(err.Error(), "p.gguf") {
		t.Fatalf("damaged table: %v", err)
	}
}

func TestWorkerMemory(t *testing.T) {
	f := filepath.Join(t.TempDir(), "memory.max")
	os.WriteFile(f, []byte("1048576\n"), 0o644)
	if got := workerMemory([]string{f}); got != 1<<20 {
		t.Fatalf("limit below the machine's memory: %d", got)
	}
	os.WriteFile(f, []byte("max\n"), 0o644)
	if got := workerMemory([]string{f}); (got == 0) != (memAvailable() == 0) {
		t.Fatalf("no limit: %d", got)
	}
}

func quietLog() *slog.Logger { return slog.New(slog.NewTextHandler(io.Discard, nil)) }
