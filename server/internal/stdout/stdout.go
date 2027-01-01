// Package stdout is standard output for a program whose output somebody keeps: fmt's functions, whose errors nobody
// looks at, but with the first error remembered, so that a program that wrote to a full disk doesn't end with 0.
package stdout

import (
	"fmt"
	"io"
	"os"
	"sync"
)

// Writer writes to a file and remembers the first write that failed.
type Writer struct {
	to  func() io.Writer
	mu  sync.Mutex
	err error
}

// Std is os.Stdout, whatever that is at the time of a write.
var Std = &Writer{to: func() io.Writer { return os.Stdout }}

// To is a Writer for another file.
func To(w io.Writer) *Writer { return &Writer{to: func() io.Writer { return w }} }

func (w *Writer) Write(b []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	n, err := w.to().Write(b)
	if err == nil && n < len(b) {
		err = io.ErrShortWrite
	}
	if err != nil && w.err == nil {
		w.err = err
	}
	return n, err
}

// Err is the first error of all writes.
func (w *Writer) Err() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.err
}

func Printf(f string, a ...any) { fmt.Fprintf(Std, f, a...) }
func Println(a ...any)          { fmt.Fprintln(Std, a...) }

// Missing is what to say when not all of the output was written, or nil.
func Missing() error {
	if err := Std.Err(); err != nil {
		return fmt.Errorf("what this command was to print is cut short or missing: %w", err)
	}
	return nil
}
