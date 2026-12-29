package main

import (
	"fmt"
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
			if err != nil || !(modelFile{f.path, f.st}).unchanged(now) || changeTime(now) != f.changed {
				return fmt.Errorf("%s has changed since it was measured, so the evidence is not about what the engine has loaded: start the server again", f.path)
			}
		}
		return nil
	}
}
