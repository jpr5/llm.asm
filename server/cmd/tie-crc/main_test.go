package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestWriteAndCheck(t *testing.T) {
	dir := t.TempDir()
	m := filepath.Join(dir, "m.gguf")
	data := bytes.Repeat([]byte{1, 2, 3, 4, 5}, 30000)
	os.WriteFile(m, data, 0o644)
	var out, errw bytes.Buffer
	if rc := run([]string{"write", m}, &out, &errw); rc != 0 {
		t.Fatalf("write: %d %s", rc, errw.String())
	}
	if rc := run([]string{"check", m}, &out, &errw); rc != 0 || !strings.Contains(out.String(), "verified") {
		t.Fatalf("check: %d %s %s", rc, out.String(), errw.String())
	}
	o := filepath.Join(dir, "MODEL.CRC")
	if rc := run([]string{"write", "-block", "4096", "-o", o, m}, &out, &errw); rc != 0 {
		t.Fatalf("write -o: %d %s", rc, errw.String())
	}
	data[100000] ^= 1
	os.WriteFile(m, data, 0o644)
	errw.Reset()
	if rc := run([]string{"check", "-crc", o, m}, &out, &errw); rc != 1 || !strings.Contains(errw.String(), "offset 98304") {
		t.Fatalf("damaged: %d %s", rc, errw.String())
	}
	if rc := run([]string{"write", "-block", "1000", m}, &out, &errw); rc != 2 {
		t.Fatalf("bad block size: %d", rc)
	}
	os.WriteFile(m, bytes.Repeat([]byte{7}, 150000), 0o644)
	out.Reset()
	if rc := run([]string{"write", "-part", "65536", "-o", o, m}, &out, &errw); rc != 0 || !strings.Contains(out.String(), "in 3 parts of 65536") {
		t.Fatalf("parts: %d %s %s", rc, out.String(), errw.String())
	}
	if rc := run([]string{"check", "-crc", o, m}, &out, &errw); rc != 0 {
		t.Fatalf("check against a check file with parts: %d %s", rc, errw.String())
	}
	if rc := run([]string{"write", "-part", "70000", m}, &out, &errw); rc != 2 {
		t.Fatalf("part size that is no whole number of blocks: %d", rc)
	}
	if rc := run([]string{"frob"}, &out, &errw); rc != 2 {
		t.Fatalf("usage: %d", rc)
	}
}
