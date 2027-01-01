package main

import (
	"encoding/binary"
	"io"
	"os"
	"path/filepath"
	"testing"
)

// writeGGUF writes a GGUF file with a few keys before general.architecture
// (every value type the scan has to step over) and nothing after it.
func writeGGUF(t *testing.T, path, arch string) {
	t.Helper()
	le := binary.LittleEndian
	b := []byte("GGUF")
	b = le.AppendUint32(b, 3)
	b = le.AppendUint64(b, 0)
	b = le.AppendUint64(b, 5)
	str := func(s string) { b = le.AppendUint64(b, uint64(len(s))); b = append(b, s...) }
	str("general.alignment")
	b = le.AppendUint32(b, 4)
	b = le.AppendUint32(b, 32)
	str("general.name")
	b = le.AppendUint32(b, 8)
	str("Some Model")
	str("x.list")
	b = le.AppendUint32(b, 9)
	b = le.AppendUint32(b, 8)
	b = le.AppendUint64(b, 2)
	str("a")
	str("bc")
	str("x.f")
	b = le.AppendUint32(b, 9)
	b = le.AppendUint32(b, 6)
	b = le.AppendUint64(b, 3)
	b = append(b, make([]byte, 12)...)
	str("general.architecture")
	b = le.AppendUint32(b, 8)
	str(arch)
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

// The default model id: the file name for a llama / qwen2 / granite / phi3 / gemma4 GGUF file,
// qwen3-0.6b for every other file (or a file that cannot be read).
func TestModelNameFor(t *testing.T) {
	dir := t.TempDir()
	for name, arch := range map[string]string{"Llama-3.2-1B-Instruct-Q8_0.gguf": "llama", "q25.GGUF": "qwen2", "granite.gguf": "granite",
		"Qwen3-0.6B.gguf": "qwen3", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf": "qwen3", "moe.gguf": "granitemoe",
		"microsoft_Phi-4-mini-instruct-Q8_0.gguf": "phi3", "phi2.gguf": "phi2", "gemma-4-12B-it-Q8_0.gguf": "gemma4",
		"DeepSeek-V4.1-Flash.gguf": "deepseek41"} {
		writeGGUF(t, filepath.Join(dir, name), arch)
	}
	os.WriteFile(filepath.Join(dir, "junk.gguf"), []byte("GGUF\x03\x00\x00\x00short"), 0o644)
	for path, want := range map[string]string{
		"Llama-3.2-1B-Instruct-Q8_0.gguf": "Llama-3.2-1B-Instruct-Q8_0", "q25.GGUF": "q25",
		"granite.gguf": "granite", "moe.gguf": "moe",
		"microsoft_Phi-4-mini-instruct-Q8_0.gguf": "microsoft_Phi-4-mini-instruct-Q8_0", "phi2.gguf": "phi2",
		"gemma-4-12B-it-Q8_0.gguf": "gemma-4-12B-it-Q8_0", "DeepSeek-V4.1-Flash.gguf": "DeepSeek-V4.1-Flash", "Qwen3-0.6B.gguf": "Qwen3-0.6B", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf": "Qwen3-4B-Instruct-2507-Q4_K_M", "junk.gguf": "qwen3-0.6b", "missing.gguf": "qwen3-0.6b", "model.asmbin": "qwen3-0.6b",
	} {
		if got := modelNameFor(filepath.Join(dir, path)); got != want {
			t.Errorf("%s: %q, want %q", path, got, want)
		}
	}
	c, _, err := parseConfig([]string{"-model", filepath.Join(dir, "q25.GGUF")}, io.Discard)
	if err != nil || c.ModelName != "q25" {
		t.Fatalf("config: %q %v", c.ModelName, err)
	}
	named := func(c Config, name string) bool { return (&Server{cfg: c}).checkModel(name) == nil }
	if !named(c, "q25") || !named(c, defaultModelName) || !named(c, "") || named(c, "q26") {
		t.Error("without a name of the operator's: the file's, the old one and none, and no other")
	}
	c, _, err = parseConfig([]string{"-model", filepath.Join(dir, "q25.GGUF"), "-model-name", "mine"}, io.Discard)
	if err != nil || c.ModelName != "mine" {
		t.Fatalf("config: %q %v", c.ModelName, err)
	}
	if !named(c, "mine") || named(c, "q25") || named(c, defaultModelName) {
		t.Error("with a name of the operator's: that one alone")
	}
}
