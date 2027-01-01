// Package onefile opens a file once.  Whoever looks at a path and then opens it can get two files: somebody else can put another one there in
// between.  So what is asked of a file, its kind, its size and its bytes, is asked of one opening (tests/security/rules/opened_again.py).
package onefile

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
)

var (
	// ErrNoFile: there is something of that name, and it's a folder, a device or a pipe.
	ErrNoFile = errors.New("not a file")
	// ErrLarge: it is larger than whoever reads it takes.
	ErrLarge = errors.New("too large")
)

// Open opens a file, and says what this opening is.  It doesn't wait for the other end of a pipe.
func Open(path string) (*os.File, fs.FileInfo, error) {
	f, err := os.OpenFile(path, os.O_RDONLY|nonblock, 0)
	if err != nil {
		return nil, nil, err
	}
	st, err := f.Stat()
	if err == nil && !st.Mode().IsRegular() {
		err = &fs.PathError{Op: "open", Path: path, Err: ErrNoFile}
	}
	if err != nil {
		f.Close()
		return nil, nil, err
	}
	return f, st, nil
}

// OpenNoLink is Open for a file that a program which isn't trusted has left: a link there would lead to another one.
func OpenNoLink(path string) (*os.File, fs.FileInfo, error) {
	f, st, err := Open(path)
	if err != nil {
		return nil, nil, err
	}
	if now, err := os.Lstat(path); err != nil || !os.SameFile(st, now) {
		f.Close()
		return nil, nil, &fs.PathError{Op: "open", Path: path, Err: ErrNoFile}
	}
	return f, st, nil
}

// All reads to the end, but no more than most bytes.
func All(r io.Reader, most int64) ([]byte, error) {
	b, err := io.ReadAll(io.LimitReader(r, most+1))
	if err == nil && int64(len(b)) > most {
		return nil, fmt.Errorf("%w: more than %d bytes", ErrLarge, most)
	}
	return b, err
}

// Read gives the bytes of a file of no more than most.
func Read(path string, most int64) ([]byte, error) {
	f, _, err := Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	b, err := All(f, most)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return b, nil
}
