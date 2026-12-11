package main

import (
	"bytes"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"llm-asm/server/internal/modelcrc"
)

func TestCheckModels(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.asmbin")
	data := bytes.Repeat([]byte("model bytes "), 50000)
	os.WriteFile(path, data, 0o644)
	var logs bytes.Buffer
	log := slog.New(slog.NewTextHandler(&logs, nil))
	cfg := Config{ModelPath: path, Verify: true}

	if r, err := checkModels(cfg, log); r != modelcrc.Unverified || err != nil {
		t.Fatalf("no check file: %v %v", r, err)
	}
	if !strings.Contains(logs.String(), "not verified") {
		t.Fatalf("no warning: %s", logs.String())
	}
	s, _ := modelcrc.Build(path, 0)
	modelcrc.WriteFile(path+modelcrc.Suffix, s)
	if r, err := checkModels(cfg, log); r != modelcrc.Verified || err != nil {
		t.Fatalf("clean: %v %v", r, err)
	}
	// a draft model without a check file leaves the state of the model
	draft := filepath.Join(dir, "draft.asmbin")
	os.WriteFile(draft, data[:1000], 0o644)
	cfg.DraftModel = draft
	if r, err := checkModels(cfg, log); r != modelcrc.Verified || err != nil {
		t.Fatalf("draft unverified: %v %v", r, err)
	}
	// one byte changed: refused, naming the offset; off skips the check
	data[len(data)/2] ^= 1
	os.WriteFile(path, data, 0o644)
	_, err := checkModels(cfg, log)
	if err == nil || !strings.Contains(err.Error(), "CRC32C mismatch at offset") || !strings.Contains(err.Error(), "TIE_VERIFY=0") {
		t.Fatalf("damaged: %v", err)
	}
	cfg.Verify = false
	if r, err := checkModels(cfg, log); r != modelcrc.Off || err != nil {
		t.Fatalf("off: %v %v", r, err)
	}
	// a damaged draft model is refused too
	cfg = Config{ModelPath: draft, DraftModel: path, Verify: true}
	if _, err := checkModels(cfg, slog.New(slog.NewTextHandler(io.Discard, nil))); err == nil {
		t.Fatal("damaged draft model passed")
	}
}

func TestVerifyFlag(t *testing.T) {
	c, _, err := parseConfig(nil, io.Discard)
	if err != nil || !c.Verify {
		t.Fatalf("default: %v %v", c.Verify, err)
	}
	t.Setenv("TIE_VERIFY", "0")
	if c, _, err = parseConfig(nil, io.Discard); err != nil || c.Verify {
		t.Fatalf("env: %v %v", c.Verify, err)
	}
	t.Setenv("TIE_VERIFY", "of")
	if c, _, err = parseConfig(nil, io.Discard); err != nil || !c.Verify {
		t.Fatalf("typo turned the check off: %v %v", c.Verify, err)
	}
	if _, _, err = parseConfig([]string{"-verify", "maybe"}, io.Discard); err == nil {
		t.Fatal("-verify maybe accepted")
	}
}

func TestMetricsModelCheck(t *testing.T) {
	m := NewMetrics()
	m.ModelCheck = "verified"
	m.InFlight = func() int { return 0 }
	m.QueueDepth = func() int { return 0 }
	m.EngineUp = func() bool { return true }
	m.Restarts = func() uint64 { return 0 }
	var b bytes.Buffer
	m.Write(&b)
	if !strings.Contains(b.String(), `asmllm_model_check{state="verified"} 1`) {
		t.Fatalf("metrics:\n%s", b.String())
	}
}
