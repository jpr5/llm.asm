package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"llm-asm/server/internal/modelcrc"
)

// archGGUF: a GGUF file of one key, general.architecture
func archGGUF(t *testing.T, dir, name, arch string) string {
	t.Helper()
	le := binary.LittleEndian
	str := func(b []byte, s string) []byte { return append(le.AppendUint64(b, uint64(len(s))), s...) }
	b := append([]byte("GGUF"), le.AppendUint32(nil, 3)...)
	b = le.AppendUint64(b, 0)
	b = le.AppendUint64(b, 1)
	b = str(b, "general.architecture")
	b = le.AppendUint32(b, 8)
	b = str(b, arch)
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestCheckPLE(t *testing.T) {
	dir := t.TempDir()
	q4, q35 := archGGUF(t, dir, "q4.gguf", "qwen4exp"), archGGUF(t, dir, "q35.gguf", "qwen35moe")
	asm := filepath.Join(dir, "m.asmbin")
	os.WriteFile(asm, []byte("ASML"), 0o644)
	for _, c := range []struct {
		name string
		cfg  Config
		err  string // "": accepted
		sl   int
	}{
		{"with its table", Config{ModelPath: q4, PLEPath: "/t", Slots: 4}, "", 1},
		{"table in ENGINE_ARGS", Config{ModelPath: q4, EngineArgs: "--fast --ple /t", Slots: 4}, "", 1},
		{"no table", Config{ModelPath: q4, Slots: 4}, "PLE_PATH", 0},
		{"named twice", Config{ModelPath: q4, PLEPath: "/t", EngineArgs: "--ple /t"}, "twice", 0},
		{"with a draft", Config{ModelPath: q4, PLEPath: "/t", DraftModel: "/d"}, "DRAFT_MODEL_PATH", 0},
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

func TestPLEEngineArgs(t *testing.T) {
	t.Setenv("PLE_PATH", "/models/ple.gguf")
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

func TestFetchSpecsFromEnv(t *testing.T) {
	sum := fetchSum(nil)
	c := Config{ModelPath: "/models/m", PLEPath: "/models/p"}
	if s, err := fetchSpecsFromEnv(c); len(s) != 0 || err != nil {
		t.Fatalf("nothing set: %v %v", s, err)
	}
	t.Setenv("PLE_URL", "https://example.com/p")
	if _, err := fetchSpecsFromEnv(c); err == nil || !strings.Contains(err.Error(), "PLE_SHA256") {
		t.Fatalf("no sha256: %v", err)
	}
	t.Setenv("PLE_SHA256", sum)
	t.Setenv("PLE_SIZE", "7")
	if s, err := fetchSpecsFromEnv(c); err != nil || len(s) != 1 || s[0].Path != "/models/p" || s[0].Size != 7 {
		t.Fatalf("the table alone: %+v %v", s, err)
	}
	if _, err := fetchSpecsFromEnv(Config{ModelPath: "/models/m"}); err == nil || !strings.Contains(err.Error(), "PLE_PATH") {
		t.Fatalf("no path: %v", err)
	}
	t.Setenv("MODEL_URL", "https://example.com/m")
	t.Setenv("MODEL_SHA256", sum)
	if s, err := fetchSpecsFromEnv(c); err != nil || len(s) != 2 || s[0].Path != "/models/m" || s[1].Path != "/models/p" {
		t.Fatalf("both: %+v %v", s, err)
	}
	if _, err := fetchSpecsFromEnv(Config{ModelPath: "/models/m", PLEPath: "/models/./m"}); err == nil {
		t.Fatal("one path for both files accepted")
	}
	t.Setenv("PLE_SIZE", "many")
	if _, err := fetchSpecsFromEnv(c); err == nil || !strings.Contains(err.Error(), "PLE_SIZE") {
		t.Fatalf("size: %v", err)
	}
}

// the table is downloaded, checked and given its check file as the model is
func TestFetchPLE(t *testing.T) {
	srv, gets, _ := fileServer(t, fetchBody, 0, false)
	path := filepath.Join(t.TempDir(), "ple.gguf")
	s := fetchSpec{Var: "PLE", URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Size: int64(len(fetchBody)), Path: path}
	var p fetchProgress
	for range 2 { // the second start downloads nothing
		if err := ensureModel(context.Background(), s, srv.Client(), quietLog(), &p); err != nil {
			t.Fatal(err)
		}
	}
	if gets.Load() != 1 {
		t.Fatalf("%d GETs", gets.Load())
	}
	if r, err := modelcrc.CheckFile(path); r != modelcrc.Verified || err != nil {
		t.Fatalf("check file: %v %v", r, err)
	}
	rec := httptest.NewRecorder()
	fetchHandler(&p).ServeHTTP(rec, httptest.NewRequest("GET", "/readyz", nil))
	if rec.Code != http.StatusServiceUnavailable || !strings.Contains(rec.Body.String(), "downloading the PLE table") {
		t.Fatal(rec.Code, rec.Body.String())
	}
	s.SHA256 = fetchSum([]byte("other"))
	if err := ensureModel(context.Background(), s, srv.Client(), quietLog(), &p); err == nil || !strings.Contains(err.Error(), "not the pinned PLE table") {
		t.Fatalf("another file under the name: %v", err)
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
	var logs bytes.Buffer
	log := slog.New(slog.NewTextHandler(&logs, nil))
	if !warnMemory(fetchSpec{Size: 22e9}, 16e9, log) || !strings.Contains(logs.String(), "less memory") {
		t.Fatal("no warning for a model larger than the memory")
	}
	for _, c := range []struct {
		s     fetchSpec
		avail int64
	}{{fetchSpec{Size: 22e9}, 32e9}, {fetchSpec{Size: 22e9}, 0}, {fetchSpec{}, 16e9}, {fetchSpec{Var: "PLE", Size: 22e9}, 16e9}} {
		if warnMemory(c.s, c.avail, log) {
			t.Errorf("warned: %+v %d", c.s, c.avail)
		}
	}
}
