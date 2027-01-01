//go:build !noreceipts

package main

import (
	"encoding/hex"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"

	"llm-asm/server/internal/modelcrc"
	"llm-asm/server/internal/modelparts"
)

// The first receipt reads the whole model file. While that goes on, requests without
// a receipt are served, only a few wait, and one whose time is up is told so.
func TestReceiptHashHoldsNobody(t *testing.T) {
	dir := t.TempDir()
	model := filepath.Join(dir, "m")
	if err := syscall.Mkfifo(model, 0o600); err != nil { // reading it blocks until somebody writes
		t.Skip(err)
	}
	s, ts := newTestServer(t, newFake("a"), func(c *Config) {
		c.PromptMode, c.ModelPath, c.MaxPending, c.QueueSize, c.RequestTimeout = "exact", model, 5, 10, 700*time.Millisecond
	})
	code := make(chan int, 20)
	for range receiptWaiters + 3 {
		go func() {
			r, err := http.Post(ts.URL+"/v1/chat/completions", "application/json",
				strings.NewReader(`{"receipt":true,"messages":[{"role":"user","content":"hi"}]}`))
			if err != nil {
				code <- 0
				return
			}
			r.Body.Close()
			code <- r.StatusCode
		}()
	}
	n := map[int]int{}
	for range 3 {
		n[<-code]++
	}
	if n[503] != 3 {
		t.Errorf("more waiters than places: %v", n)
	}
	if s.pending.len() != 0 {
		t.Errorf("%d places held by requests that wait for the fingerprint", s.pending.len())
	}
	if r, m := post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`); r.StatusCode != 200 {
		t.Errorf("a request without a receipt: %d %v", r.StatusCode, m)
	}
	for range receiptWaiters {
		n[<-code]++
	}
	if n[504] != receiptWaiters {
		t.Errorf("requests whose time is up: %v", n)
	}
	w, err := os.OpenFile(model, os.O_WRONLY, 0) // let the reader end
	if err != nil {
		t.Fatal(err)
	}
	w.Close()
	<-s.receipts.done
}

// The first receipt waits for the model file's fingerprint, and the engine can get ready
// meanwhile: the request must not go on with what was known before.
func TestReceiptWhileLoading(t *testing.T) {
	s, ts, eng := loadingServer(t)
	s.receipts.once.Do(func() {}) // the fingerprint takes as long as this test wants
	got := make(chan int, 1)
	go func() {
		code, _ := postRaw(t, ts.URL, `{"messages":[{"role":"user","content":"hi"}],"receipt":true}`)
		got <- code
	}()
	time.Sleep(50 * time.Millisecond)
	eng.ready.Store(true)
	s.receiptHash()
	if code := <-got; code != 503 || eng.calls != 0 {
		t.Errorf("a request with a receipt from before the engine was ready: %d, %d requests to the engine", code, eng.calls)
	}
}

func TestModelInParts(t *testing.T) {
	dir := t.TempDir()
	at := func(i, n int) string { return filepath.Join(dir, fmt.Sprintf("m-%05d-of-%05d.gguf", i, n)) }
	for i := range 4 {
		os.WriteFile(at(i+1, 4), []byte("GGUF"), 0o644)
	}

	// every file against its check file
	all := []string{at(1, 4), at(2, 4), at(3, 4), at(4, 4)}
	for _, p := range all {
		s, _ := modelcrc.Build(p, 0)
		modelcrc.WriteFile(p+modelcrc.Suffix, s)
	}
	cfg := Config{ModelPath: at(1, 4), Verify: true}
	if r, err := checkModels(cfg, quietLog()); r != modelcrc.Verified || err != nil {
		t.Errorf("all checked: %v %v", r, err)
	}
	os.WriteFile(at(4, 4), []byte("GGUX"), 0o644)
	if _, err := checkModels(cfg, quietLog()); err == nil || !strings.Contains(err.Error(), "00004-of") {
		t.Errorf("a damaged later file: %v", err)
	}
	os.Remove(at(4, 4) + modelcrc.Suffix)
	if r, err := checkModels(cfg, quietLog()); r != modelcrc.Unverified || err != nil {
		t.Errorf("one without a check file: %v %v", r, err)
	}

	// attested and named by one hash over all of them
	want, err := modelparts.SHA256(at(1, 4), "")
	if err != nil {
		t.Fatal(err)
	}
	cfg.sums = sumModels(cfg, quietLog())
	if got, err := cfg.modelSum(at(1, 4)); hex.EncodeToString(got) != want || err != nil {
		t.Errorf("measured %x %v, want %s", got, err, want)
	}
	cfg.modelFiles = statModel(cfg)
	srv := &Server{cfg: cfg, log: quietLog()}
	srv.receipts = newReceiptFacts(cfg)
	load := func() error { _, err := srv.receiptLoad(t.Context(), func() {}); return err }
	load()
	if f := srv.receipts; f.err != nil || f.model.SHA256 != want || cfg.beside(readyTable, f.sum) != (besideModel{}) {
		t.Errorf("receipts name %+v (%v), want %s", f.model, f.err, want)
	}
	stay := partsStay(cfg)
	if err := stay(); err != nil || load() != nil {
		t.Errorf("nothing has changed: %v %v", err, load())
	}
	// one that goes, or changes: no evidence and no receipts any more
	os.Rename(at(3, 4), at(8, 8))
	if stay() == nil || load() == nil {
		t.Error("a file is gone")
	}
	if cfg.sums = sumModels(cfg, quietLog()); cfg.sums[at(3, 4)] != nil {
		t.Error("a file that is gone has a hash")
	}
	if got, err := cfg.modelSum(at(1, 4)); err != nil || hex.EncodeToString(got) == want {
		t.Errorf("without one: %x %v", got, err)
	}
	os.Rename(at(8, 8), at(3, 4))
	if _, err := cfg.modelSum(at(1, 4)); err == nil {
		t.Error("one that wasn't read has a place in the hash")
	}
	if stay() != nil || load() != nil {
		t.Error("it is back")
	}
	os.WriteFile(at(3, 4), []byte("GGUF and more"), 0o644)
	if load() == nil {
		t.Error("a later file has changed")
	}
	// its table elsewhere, as Qwen4's: one file and a table; and among the files: all of them
	two := Config{ModelPath: at(1, 2), PLEPath: at(2, 2)}
	for _, p := range []string{at(1, 2), at(2, 2)} {
		os.WriteFile(p, []byte(p), 0o644)
	}
	if got := two.allFiles(); !slices.Equal(got, []string{at(1, 2), at(2, 2)}) || len(two.partsOf(two.ModelPath)) != 1 {
		t.Errorf("a model and its table: %q", got)
	}
	two.PLEPath = ""
	if len(two.partsOf(two.ModelPath)) != 2 {
		t.Error("two files")
	}
}

// A setting of 32 bits has the fewest digits that give it back.
func TestReceiptNumbers(t *testing.T) {
	if got := string(float32Number(0x1p-12)); got != "0.00024414062" {
		t.Errorf("a receipt's temperature of 2^-12: %s", got)
	}
}
