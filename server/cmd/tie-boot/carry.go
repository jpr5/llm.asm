package main

import (
	"crypto/sha256"
	"encoding/base64"
	"fmt"
	"hash/crc32"
	"io"
	"strings"
	"sync"
)

// carry writes data to the serial console for a program at the other end
// (scripts/gpu/cc_image.py, carried). The kernel's lines fall into the
// middle of others there, so the data goes in short lines, each with its
// number and a checksum, three times over, and line 0 has the SHA-256 of it
// all.
func carry(w io.Writer, name string, data []byte) {
	const n = 48
	sum := sha256.Sum256(data)
	parts := [][]byte{sum[:]}
	for ; len(data) > n; data = data[n:] {
		parts = append(parts, data[:n])
	}
	parts = append(parts, data)
	for range 3 {
		for i, p := range parts {
			body := fmt.Sprintf("%s %d/%d %s", name, i, len(parts), base64.StdEncoding.EncodeToString(p))
			fmt.Fprintf(w, "carry %08x %s .\n", crc32.ChecksumIEEE([]byte(body)), body)
		}
	}
}

// record is what the self test's program has said so far, to be carried at its end.
var record struct {
	sync.Mutex
	strings.Builder
}

func tell(line string) {
	fmt.Println(line)
	record.Lock()
	defer record.Unlock()
	record.WriteString(line + "\n")
}
