//go:build unix

package onefile

import (
	"errors"
	"os"
	"path/filepath"
	"syscall"
	"testing"
	"time"
)

// What isn't a file, or is too large, is refused, and nobody waits for the other end of a pipe.
func TestOpen(t *testing.T) {
	dir := t.TempDir()
	file, link, pipe := filepath.Join(dir, "file"), filepath.Join(dir, "link"), filepath.Join(dir, "pipe")
	if err := errors.Join(os.WriteFile(file, []byte("12345"), 0o600), os.Symlink(file, link), syscall.Mkfifo(pipe, 0o600)); err != nil {
		t.Fatal(err)
	}
	done := make(chan bool)
	go func() {
		defer close(done)
		for path, want := range map[string]error{file: nil, link: nil, dir: ErrNoFile, pipe: ErrNoFile, file + "x": os.ErrNotExist} {
			if b, err := Read(path, 5); !errors.Is(err, want) || (string(b) == "12345") != (want == nil) {
				t.Errorf("%s: %q %v", path, b, err)
			}
		}
	}()
	select {
	case <-done:
	case <-time.After(time.Minute):
		t.Fatal("it waits for a pipe")
	}
	if _, err := Read(file, 4); !errors.Is(err, ErrLarge) {
		t.Error(err)
	}
	for path, want := range map[string]error{file: nil, link: ErrNoFile} {
		if f, _, err := OpenNoLink(path); !errors.Is(err, want) {
			t.Errorf("%s: %v", path, err)
		} else if err == nil {
			f.Close()
		}
	}
}
