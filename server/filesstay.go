package main

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
)

// filesStay notes files before they are measured (attest.go). What it gives says whether they are
// still the same, which is asked each time that an engine has loaded them: also one that was
// started again, long after the evidence was made for what the files held then. It sees a file that
// was replaced or written to, by its inode, its size and the times that the system keeps. It doesn't
// see what an engine reads later from a file that it has mapped.
func filesStay(paths ...string) func() error {
	type file struct {
		path    string
		st      os.FileInfo
		changed string
	}
	var files []file
	for _, p := range paths {
		if p != "" {
			st, _ := os.Stat(p) // nil: measuring it says why
			files = append(files, file{p, st, changeTime(st)})
		}
	}
	return func() error {
		for _, f := range files {
			now, err := os.Stat(f.path)
			if err != nil || !(modelFile{path: f.path, st: f.st}).unchanged(now) || changeTime(now) != f.changed {
				return fmt.Errorf("%s has changed since it was measured, so the evidence is not about what the engine has loaded: start the server again", f.path)
			}
		}
		return nil
	}
}

type modelFile struct {
	path string
	st   os.FileInfo
	sum  *onceSum
}

// statModel notes the model's files. main calls it before the engine opens them.
func statModel(cfg Config) []modelFile {
	var files []modelFile
	for _, p := range append(cfg.partsOf(cfg.ModelPath), cfg.PLEPath, cfg.MTPPath) {
		if p != "" {
			st, _ := os.Stat(p) // nil: no receipts (unchanged)
			files = append(files, modelFile{p, st, &onceSum{done: make(chan struct{})}})
		}
	}
	return files
}

// unchanged: now is the file seen at start: the same device and inode, size
// and modification time.
func (m modelFile) unchanged(now os.FileInfo) bool {
	return m.st != nil && os.SameFile(m.st, now) && m.st.Size() == now.Size() && m.st.ModTime().Equal(now.ModTime())
}

var errModelChanged = errors.New("the model file has changed since the server started, so there is no fingerprint of the one the engine loaded; restart the server")

// hash: the file's SHA-256, if it is still the one of the start
func (m modelFile) hash() (string, error) {
	file, err := os.Open(m.path)
	if err != nil {
		return "", err
	}
	defer file.Close()
	if now, err := file.Stat(); err != nil || !m.unchanged(now) {
		return "", errModelChanged
	}
	h := sha256.New()
	if _, err := io.CopyBuffer(struct{ io.Writer }{h}, struct{ io.Reader }{file}, make([]byte, 1<<20)); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
