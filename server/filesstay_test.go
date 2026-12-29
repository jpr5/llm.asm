package main

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"
)

func TestFilesStay(t *testing.T) {
	dir := t.TempDir()
	put := func(name, s string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(s), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	a, b := put("engine", "engine"), put("model", "weights")
	same := filesStay(a, b, "")
	if err := same(); err != nil {
		t.Fatal(err)
	}
	st, _ := os.Stat(b)
	time.Sleep(20 * time.Millisecond)
	put("model", "WEIGHTS")
	if same() == nil {
		t.Error("written to: not seen")
	}
	if os.Chtimes(b, st.ModTime(), st.ModTime()); runtime.GOOS == "linux" && same() == nil {
		t.Error("written to, and the time set back: not seen")
	}
	same = filesStay(a, b)
	put("new", "WEIGHTS")
	os.Rename(filepath.Join(dir, "new"), b)
	if same() == nil {
		t.Error("another file in its place: not seen")
	}
	same = filesStay(a, b)
	os.Remove(b)
	if same() == nil {
		t.Error("gone: not seen")
	}
}

// An engine that is started again after its model was exchanged isn't used.
func TestSupervisorFilesChanged(t *testing.T) {
	model := filepath.Join(t.TempDir(), "model")
	os.WriteFile(model, []byte("weights"), 0o644)
	s := newTestSupervisorWith(t, "crash", time.Second, func(c *SupervisorConfig) { c.Unchanged = filesStay(model) })
	waitReady(t, s, true)
	os.WriteFile(model, []byte("other weights"), 0o644)
	s.Generate(t.Context(), simpleReq(3), func(uint32, []byte) error { return nil }) // it ends
	for end := time.Now().Add(5 * time.Second); s.Restarts() < 3 && time.Now().Before(end); time.Sleep(5 * time.Millisecond) {
		if s.Restarts() > 0 && s.Ready() {
			t.Fatal("ready with another model than the one measured")
		}
	}
	if s.Restarts() < 3 || s.Ready() {
		t.Errorf("%d restarts, ready %v", s.Restarts(), s.Ready())
	}
}
