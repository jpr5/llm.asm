package main

import (
	"fmt"
	"os"
	"syscall"
)

// changeTime is when the file's bytes, name or rights last changed. No program can set it, as it can the
// modification time.
func changeTime(st os.FileInfo) string {
	if st == nil {
		return ""
	}
	if s, ok := st.Sys().(*syscall.Stat_t); ok {
		return fmt.Sprintf("%d.%09d", s.Ctim.Sec, s.Ctim.Nsec)
	}
	return ""
}
