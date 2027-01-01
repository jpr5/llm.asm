// Package modelparts knows a GGUF model in several files, NAME-00001-of-00009.gguf and so on: its first
// file is named, and the engines find the others beside it (shared/parts.inc, aarch64/parts.inc). Such a
// model has one SHA-256, too, made of its files' own; the server measures and names it, tie compares it.
package modelparts

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"strconv"
	"sync"
)

// Max is the most files that the engines take.
const Max = 256

// List is the first line of the text whose SHA-256 is that of a model in several files. A line for each
// file follows, in their order: its SHA-256 in small hexadecimal letters, or "-" for one that isn't there.
const List = "tie-model-files/1\n"

// split splits the name of a first file into what comes before "-00001-of-" and the number of files; 0: another name.
func split(path string) (name string, files int) {
	const first, end = "-00001-of-", ".gguf"
	i := len(path) - len(first+"00009"+end)
	if i < 0 || path[i:i+len(first)] != first || path[len(path)-len(end):] != end {
		return "", 0
	}
	digits := path[i+len(first) : len(path)-len(end)]
	for _, c := range digits {
		if c < '0' || c > '9' {
			return "", 0
		}
	}
	files, _ = strconv.Atoi(digits)
	return path[:i], files
}

// Names are the names of all files of the model whose first is path, there or not; only path if that isn't
// the name of a first file.
func Names(path string) []string {
	name, n := split(path)
	if n < 1 || n > Max {
		return []string{path}
	}
	l := []string{path}
	for i := 2; i <= n; i++ {
		l = append(l, fmt.Sprintf("%s-%05d-of-%05d.gguf", name, i, n))
	}
	return l
}

// Files are the files that the engine may read for the model at path, path first. "" stands for one that
// isn't there (the engine stops, or doesn't need it: the table of n-gram rows, when another was named).
// table is that other file (--ple, TIE_PLE_PATH), or "". A model whose second file is its table, and named as
// such, has one file.
func Files(path, table string) []string {
	files := []string{path}
	ple, err := os.Stat(table)
	if err != nil {
		ple = nil
	}
	more := false
	for _, p := range Names(path)[1:] {
		st, err := os.Stat(p)
		if err != nil {
			p = ""
		} else if ple == nil || !os.SameFile(st, ple) {
			more = true
		}
		files = append(files, p)
	}
	if !more {
		return files[:1]
	}
	return files
}

// There are those of Files that are there.
func There(files []string) []string {
	var l []string
	for _, f := range files {
		if f != "" {
			l = append(l, f)
		}
	}
	return l
}

// Sum is the SHA-256 of a model: that of its only file, or that of the List. sum gives a file's own.
func Sum(files []string, sum func(path string) ([]byte, error)) ([]byte, error) {
	if len(files) == 1 {
		return sum(files[0])
	}
	h := sha256.New()
	io.WriteString(h, List)
	for _, f := range files {
		line := "-"
		if f != "" {
			s, err := sum(f)
			if err != nil {
				return nil, err
			}
			line = hex.EncodeToString(s)
		}
		io.WriteString(h, line+"\n")
	}
	return h.Sum(nil), nil
}

// Read reads files side by side and gives the SHA-256 of each, or of those that it could read and the first error.
func Read(files []string) (map[string][]byte, error) {
	sums := map[string][]byte{}
	var first error
	var mu sync.Mutex
	var wg sync.WaitGroup
	for _, path := range There(files) {
		wg.Go(func() {
			s, err := read(path)
			mu.Lock()
			defer mu.Unlock()
			if err == nil {
				sums[path] = s
			} else if first == nil {
				first = err
			}
		})
	}
	wg.Wait()
	return sums, first
}

func read(path string) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.CopyBuffer(struct{ io.Writer }{h}, struct{ io.Reader }{f}, make([]byte, 1<<20)); err != nil {
		return nil, err
	}
	return h.Sum(nil), nil
}

// SHA256 reads the model at path, all of its files, and gives its SHA-256 in hexadecimal. table: as for Files.
func SHA256(path, table string) (string, error) {
	files := Files(path, table)
	sums, err := Read(files)
	if err != nil {
		return "", err
	}
	s, err := Sum(files, func(p string) ([]byte, error) { return sums[p], nil })
	return hex.EncodeToString(s), err
}
