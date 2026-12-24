package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/verify"
)

// AMD's list beside saved evidence is read again, and one of an earlier run goes.
func TestAMDRevocationKept(t *testing.T) {
	dir, list := t.TempDir(), []byte("a list")
	read := func(name string) []byte {
		t.Helper()
		b, err := os.ReadFile(testdata + name + "-evidence.json")
		if err != nil {
			t.Fatal(err)
		}
		var ev attest.Evidence
		if err := json.Unmarshal(b, &ev); err != nil {
			t.Fatal(err)
		}
		var e verify.Expect
		if err := amdRevocation(&e, &ev, dir, false); err != nil {
			t.Fatal(err)
		}
		return e.AMDRevocation
	}
	if b := read("azure-snp"); b != nil {
		t.Errorf("no file, and got %q", b)
	}
	if err := saveAMD(dir, list); err != nil {
		t.Fatal(err)
	}
	for name, want := range map[string][]byte{"azure-snp": list, "aws-snp": list, "azure-tdx": nil} {
		if b := read(name); !bytes.Equal(b, want) {
			t.Errorf("%s: %q, want %q", name, b, want)
		}
	}
	for range 2 {
		if err := saveAMD(dir, nil); err != nil {
			t.Fatal(err)
		}
	}
	if exists(filepath.Join(dir, amdFile)) {
		t.Error("the earlier run's list is still there")
	}
}
