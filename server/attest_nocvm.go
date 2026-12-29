//go:build attest && nocvm

package main

import (
	"fmt"
	"log/slog"

	"llm-asm/server/internal/attest"
)

func openCVM(cfg Config, _ attest.Options, platform string, _ *slog.Logger) (*attest.Device, string, error) {
	return nil, "", fmt.Errorf("ATTEST_PLATFORM=%s is evidence of an x86-64 machine: this image is for ARM64, where AWS's NitroTPM is what there is (nitrotpm, or auto)", platform)
}
