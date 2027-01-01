//go:build attest && !nocvm

package main

import (
	"bytes"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"syscall"
	"testing"

	"llm-asm/server/internal/nvgpu"
)

// A machine without a GPU, or with one that proves nothing, still gives its proof, and says which it is.
func TestConfidentialGPU(t *testing.T) {
	was := openGPU
	defer func() { openGPU = was }()
	there := new(nvgpu.GPU)
	for _, c := range []struct {
		gpu  *nvgpu.GPU
		err  error
		says string
	}{
		{nil, fmt.Errorf("/dev/nvidiactl: %w", syscall.ENOENT), ""},
		{nil, errors.New("the GPU is not in confidential mode"), "the proof says nothing about the GPU"},
		{nil, fmt.Errorf("/dev/nvidia0: %w", syscall.EACCES), "permission denied"},
		{there, nil, "its own report goes with the proof"},
	} {
		openGPU = func() (*nvgpu.GPU, error) { return c.gpu, c.err }
		var b bytes.Buffer
		if got := confidentialGPU(slog.New(slog.NewTextHandler(&b, nil))); got != c.gpu {
			t.Errorf("%v: %v", c.err, got)
		}
		if s := b.String(); !strings.Contains(s, c.says) || c.says == "" && s != "" {
			t.Errorf("%v: %q", c.err, s)
		}
	}
}
