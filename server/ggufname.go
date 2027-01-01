package main

// The model id without TIE_MODEL_NAME: a GGUF file's name without ".gguf"; "qwen3-0.6b" for an .asmbin file, which doesn't say what it
// is, and for a file that can't be read.  A server that nobody gave a name answers to "qwen3-0.6b" too: every file of Qwen's
// architectures had that name once, whatever it was, and clients have it.

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"

	"llm-asm/server/internal/modelgate"
	"llm-asm/server/internal/rules"
)

const defaultModelName = "qwen3-0.6b"

func modelNameFor(path string) string {
	base := filepath.Base(path)
	if !strings.EqualFold(filepath.Ext(base), ".gguf") {
		return defaultModelName
	}
	if arch, _ := ggufArch(path); arch != "" {
		return base[:len(base)-len(".gguf")]
	}
	return defaultModelName
}

// ggufArch reads general.architecture from a GGUF file.
func ggufArch(path string) (string, error) { return ggufText(path, "general.architecture") }

// toolWords is the text of the model file's own chat template that the rules for tools ask for, "" if it isn't there.
func toolWords(path string) string {
	t, _ := ggufText(path, "tokenizer.chat_template")
	return rules.Tools.Template.Text(t)
}

// ggufText gives the text of a key.
func ggufText(path, key string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return "", err
	}
	return ggufTextFrom(f, st.Size(), key)
}

func ggufTextFrom(r io.ReaderAt, size int64, key string) (string, error) {
	h, err := modelgate.Look(r, size)
	if err != nil {
		return "", err
	}
	if s, ok := h.Text(r, key); ok {
		return s, nil
	}
	return "", errors.New("GGUF file without " + key)
}

// ggufHasTensor: a GGUF file that lists a tensor of this name
func ggufHasTensor(path, name string) bool {
	h, err := modelgate.File(path)
	return err == nil && h.Has(name)
}
